#import "../engine/ane_direct.h"
#import "../include/star_physics.h"
#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <IOSurface/IOSurfaceRef.h>
#import <Metal/Metal.h>
#import <ctype.h>
#import <math.h>
#import <stdio.h>
#import <stdlib.h>
#import <string.h>
#import <unistd.h>
#import <algorithm>
#import <string>
#import <unordered_map>
#import <vector>

namespace {

// Minimal Protocol Buffer wire encoder for CoreML.Specification.Model + MILSpec.Program.
struct PbBuf {
    std::vector<uint8_t> data;

    void varint(uint64_t v) {
        while (true) {
            uint8_t b = (uint8_t)(v & 0x7Fu);
            v >>= 7;
            if (v) data.push_back((uint8_t)(b | 0x80u));
            else { data.push_back(b); break; }
        }
    }

    void tag(uint32_t field, uint32_t wire) {
        varint(((uint64_t)field << 3) | (uint64_t)wire);
    }

    void f_varint(uint32_t field, uint64_t v) {
        tag(field, 0);
        varint(v);
    }

    void f_bytes(uint32_t field, const void *ptr, size_t len) {
        tag(field, 2);
        varint((uint64_t)len);
        const uint8_t *p = (const uint8_t *)ptr;
        data.insert(data.end(), p, p + len);
    }

    void f_buf(uint32_t field, const PbBuf &child) {
        f_bytes(field, child.data.data(), child.data.size());
    }

    void f_str(uint32_t field, const std::string &s) {
        f_bytes(field, s.data(), s.size());
    }

    void f_map_str_buf(uint32_t field, const std::string &k, const PbBuf &v) {
        PbBuf entry;
        entry.f_str(1, k);
        entry.f_buf(2, v);
        f_buf(field, entry);
    }
};

enum MilDataType : uint32_t {
    MIL_DT_BOOL = 1,
    MIL_DT_STRING = 2,
    MIL_DT_FP16 = 10,
    MIL_DT_FP32 = 11,
    MIL_DT_INT32 = 23,
};

struct MilTypeSpec {
    MilDataType dtype = MIL_DT_FP16;
    std::vector<int64_t> dims;
    bool isTensor = false;
};

static uint16_t float_to_fp16_bits(float f) {
    if (!isfinite(f)) f = 0.0f;
    else if (f > 65504.0f) f = 65504.0f;
    else if (f < -65504.0f) f = -65504.0f;
    __fp16 h = (__fp16)f;
    uint16_t bits = 0;
    memcpy(&bits, &h, 2);
    return bits;
}

static PbBuf pb_value_type(const MilTypeSpec &ts) {
    PbBuf tt;
    tt.f_varint(1, (uint64_t)ts.dtype);
    tt.f_varint(2, (uint64_t)ts.dims.size());
    for (int64_t d : ts.dims) {
        PbBuf cd;
        cd.f_varint(1, (uint64_t)d);
        PbBuf dim;
        dim.f_buf(1, cd);
        tt.f_buf(3, dim);
    }
    PbBuf vt;
    vt.f_buf(1, tt);
    return vt;
}

static PbBuf pb_named_value_type(const std::string &name, const MilTypeSpec &ts) {
    PbBuf nvt;
    nvt.f_str(1, name);
    nvt.f_buf(2, pb_value_type(ts));
    return nvt;
}

static PbBuf pb_val_string(const std::string &s) {
    MilTypeSpec ts;
    ts.dtype = MIL_DT_STRING;
    PbBuf rs;
    rs.f_str(1, s);
    PbBuf tv;
    tv.f_buf(4, rs);
    PbBuf iv;
    iv.f_buf(1, tv);
    PbBuf v;
    v.f_buf(2, pb_value_type(ts));
    v.f_buf(3, iv);
    return v;
}

static PbBuf pb_val_bool(const MilTypeSpec &ts, const std::vector<bool> &vals) {
    PbBuf packed;
    for (bool b : vals) packed.varint(b ? 1 : 0);
    PbBuf rb;
    rb.f_buf(1, packed);
    PbBuf tv;
    tv.f_buf(3, rb);
    PbBuf iv;
    iv.f_buf(1, tv);
    PbBuf v;
    v.f_buf(2, pb_value_type(ts));
    v.f_buf(3, iv);
    return v;
}

static PbBuf pb_val_int32(const MilTypeSpec &ts, const std::vector<int32_t> &vals) {
    PbBuf packed;
    for (int32_t x : vals) packed.varint((uint64_t)(int64_t)x);
    PbBuf ri;
    ri.f_buf(1, packed);
    PbBuf tv;
    tv.f_buf(2, ri);
    PbBuf iv;
    iv.f_buf(1, tv);
    PbBuf v;
    v.f_buf(2, pb_value_type(ts));
    v.f_buf(3, iv);
    return v;
}

static PbBuf pb_val_fp16(const MilTypeSpec &ts, const std::vector<float> &vals) {
    std::vector<uint8_t> raw;
    raw.reserve(vals.size() * 2);
    for (float f : vals) {
        uint16_t h = float_to_fp16_bits(f);
        raw.push_back((uint8_t)(h & 0xFFu));
        raw.push_back((uint8_t)((h >> 8) & 0xFFu));
    }
    PbBuf rb;
    rb.f_bytes(1, raw.data(), raw.size());
    PbBuf tv;
    tv.f_buf(7, rb);
    PbBuf iv;
    iv.f_buf(1, tv);
    PbBuf v;
    v.f_buf(2, pb_value_type(ts));
    v.f_buf(3, iv);
    return v;
}

static PbBuf pb_val_fp32(const MilTypeSpec &ts, const std::vector<float> &vals) {
    std::vector<uint8_t> raw(vals.size() * 4);
    for (size_t i = 0; i < vals.size(); i++) {
        memcpy(raw.data() + i * 4, &vals[i], 4);
    }
    PbBuf rf;
    rf.f_bytes(1, raw.data(), raw.size());
    PbBuf tv;
    tv.f_buf(1, rf);
    PbBuf iv;
    iv.f_buf(1, tv);
    PbBuf v;
    v.f_buf(2, pb_value_type(ts));
    v.f_buf(3, iv);
    return v;
}

static PbBuf pb_val_blobfile(const MilTypeSpec &ts, const std::string &path, uint64_t offset) {
    PbBuf bf;
    bf.f_str(1, path);
    bf.f_varint(2, offset);
    PbBuf v;
    v.f_buf(2, pb_value_type(ts));
    v.f_buf(5, bf);
    return v;
}

static PbBuf pb_arg_names(const std::vector<std::string> &names) {
    PbBuf arg;
    for (const auto &nm : names) {
        PbBuf binding;
        binding.f_str(1, nm);
        arg.f_buf(1, binding);
    }
    return arg;
}

static PbBuf pb_array_feature_desc(const std::string &name, const MilTypeSpec &ts) {
    PbBuf aft;
    for (int64_t d : ts.dims) aft.f_varint(1, (uint64_t)d);
    uint64_t arrDt = (ts.dtype == MIL_DT_FP16) ? 65552ULL :
                     (ts.dtype == MIL_DT_FP32) ? 65568ULL : 131104ULL;
    aft.f_varint(2, arrDt);
    PbBuf ft;
    ft.f_buf(5, aft);
    PbBuf fd;
    fd.f_str(1, name);
    fd.f_buf(3, ft);
    return fd;
}

struct MilLexer {
    const std::string &src;
    size_t pos = 0;

    explicit MilLexer(const std::string &s) : src(s) {}

    void skip_ws() {
        while (pos < src.size() && isspace((unsigned char)src[pos])) pos++;
    }

    bool eof() {
        skip_ws();
        return pos >= src.size();
    }

    char peek() {
        skip_ws();
        return (pos < src.size()) ? src[pos] : '\0';
    }

    bool consume(char c) {
        skip_ws();
        if (pos < src.size() && src[pos] == c) {
            pos++;
            return true;
        }
        return false;
    }

    bool consume_kw(const char *kw) {
        skip_ws();
        size_t len = strlen(kw);
        if (pos + len <= src.size() && src.compare(pos, len, kw) == 0) {
            size_t next = pos + len;
            if (next == src.size() || (!isalnum((unsigned char)src[next]) && src[next] != '_')) {
                pos = next;
                return true;
            }
        }
        return false;
    }

    std::string read_ident() {
        skip_ws();
        size_t start = pos;
        while (pos < src.size() && (isalnum((unsigned char)src[pos]) || src[pos] == '_')) pos++;
        return src.substr(start, pos - start);
    }

    std::string read_quoted_string() {
        skip_ws();
        if (pos >= src.size() || src[pos] != '"') return "";
        pos++;
        std::string out;
        while (pos < src.size() && src[pos] != '"') {
            if (src[pos] == '\\' && pos + 1 < src.size()) {
                pos++;
                out.push_back(src[pos++]);
            } else {
                out.push_back(src[pos++]);
            }
        }
        if (pos < src.size() && src[pos] == '"') pos++;
        return out;
    }

    std::string read_number_token() {
        skip_ws();
        size_t start = pos;
        if (pos < src.size() && (src[pos] == '-' || src[pos] == '+')) pos++;
        while (pos < src.size() &&
               (isalnum((unsigned char)src[pos]) || src[pos] == '.' || src[pos] == '+' || src[pos] == '-')) {
            if ((src[pos] == '+' || src[pos] == '-') &&
                pos > start && src[pos - 1] != 'e' && src[pos - 1] != 'E' && src[pos - 1] != 'p' && src[pos - 1] != 'P') {
                break;
            }
            pos++;
        }
        return src.substr(start, pos - start);
    }
};

static bool parse_dtype(const std::string &tok, MilDataType &out) {
    if (tok == "fp16") { out = MIL_DT_FP16; return true; }
    if (tok == "fp32") { out = MIL_DT_FP32; return true; }
    if (tok == "int32") { out = MIL_DT_INT32; return true; }
    if (tok == "bool") { out = MIL_DT_BOOL; return true; }
    if (tok == "string") { out = MIL_DT_STRING; return true; }
    return false;
}

static bool parse_type_spec(MilLexer &lex, MilTypeSpec &out) {
    out = MilTypeSpec{};
    std::string head = lex.read_ident();
    if (head == "tensor") {
        out.isTensor = true;
        if (!lex.consume('<')) return false;
        std::string dtStr = lex.read_ident();
        if (!parse_dtype(dtStr, out.dtype)) return false;
        if (!lex.consume(',')) return false;
        if (!lex.consume('[')) return false;
        while (!lex.eof() && lex.peek() != ']') {
            std::string num = lex.read_number_token();
            if (num.empty()) return false;
            out.dims.push_back(strtoll(num.c_str(), NULL, 10));
            lex.consume(',');
        }
        if (!lex.consume(']')) return false;
        if (!lex.consume('>')) return false;
        return true;
    }
    return parse_dtype(head, out.dtype);
}

static bool parse_const_value(MilLexer &lex, PbBuf &outVal) {
    MilTypeSpec ts;
    if (!parse_type_spec(lex, ts)) return false;
    if (!lex.consume('(')) return false;

    if (lex.consume_kw("BLOBFILE")) {
        if (!lex.consume('(')) return false;
        std::string blobPath;
        uint64_t offset = 0;
        while (!lex.eof() && lex.peek() != ')') {
            std::string k = lex.read_ident();
            if (!lex.consume('=')) return false;
            if (k == "path") {
                if (!lex.consume_kw("string") || !lex.consume('(')) return false;
                blobPath = lex.read_quoted_string();
                if (!lex.consume(')')) return false;
            } else if (k == "offset") {
                std::string ut = lex.read_ident();
                if (!lex.consume('(')) return false;
                std::string num = lex.read_number_token();
                offset = strtoull(num.c_str(), NULL, 10);
                if (!lex.consume(')')) return false;
            } else {
                return false;
            }
            lex.consume(',');
        }
        if (!lex.consume(')') || !lex.consume(')')) return false;
        outVal = pb_val_blobfile(ts, blobPath, offset);
        return true;
    }

    if (ts.dtype == MIL_DT_STRING) {
        std::string s = lex.read_quoted_string();
        if (!lex.consume(')')) return false;
        outVal = pb_val_string(s);
        return true;
    }

    if (ts.dtype == MIL_DT_BOOL) {
        std::vector<bool> vals;
        int depth = 0;
        while (!lex.eof()) {
            char c = lex.peek();
            if (c == '[') { lex.consume('['); depth++; continue; }
            if (c == ']') { lex.consume(']'); depth--; continue; }
            if (c == ',') { lex.consume(','); continue; }
            if (c == ')' && depth == 0) { lex.consume(')'); break; }
            std::string b = lex.read_ident();
            if (b == "true") vals.push_back(true);
            else if (b == "false") vals.push_back(false);
            else return false;
        }
        outVal = pb_val_bool(ts, vals);
        return true;
    }

    if (ts.dtype == MIL_DT_INT32) {
        std::vector<int32_t> vals;
        int depth = 0;
        while (!lex.eof()) {
            char c = lex.peek();
            if (c == '[') { lex.consume('['); depth++; continue; }
            if (c == ']') { lex.consume(']'); depth--; continue; }
            if (c == ',') { lex.consume(','); continue; }
            if (c == ')' && depth == 0) { lex.consume(')'); break; }
            std::string num = lex.read_number_token();
            if (num.empty()) return false;
            vals.push_back((int32_t)strtol(num.c_str(), NULL, 10));
        }
        outVal = pb_val_int32(ts, vals);
        return true;
    }

    if (ts.dtype == MIL_DT_FP16 || ts.dtype == MIL_DT_FP32) {
        std::vector<float> vals;
        int depth = 0;
        while (!lex.eof()) {
            char c = lex.peek();
            if (c == '[') { lex.consume('['); depth++; continue; }
            if (c == ']') { lex.consume(']'); depth--; continue; }
            if (c == ',') { lex.consume(','); continue; }
            if (c == ')' && depth == 0) { lex.consume(')'); break; }
            std::string num = lex.read_number_token();
            if (num.empty()) return false;
            vals.push_back(strtof(num.c_str(), NULL));
        }
        outVal = (ts.dtype == MIL_DT_FP16) ? pb_val_fp16(ts, vals) : pb_val_fp32(ts, vals);
        return true;
    }
    return false;
}

static bool mil_text_to_coreml_model_bytes(
    const char *milText,
    std::vector<uint8_t> &outModelBytes,
    std::string &errOut
) {
    std::string src(milText ? milText : "");
    size_t funcPos = src.find("func main<");
    if (funcPos == std::string::npos) {
        errOut = "MIL text missing 'func main<'";
        return false;
    }
    MilLexer lex(src);
    lex.pos = funcPos;
    if (!lex.consume_kw("func") || !lex.consume_kw("main") || !lex.consume('<')) {
        errOut = "Malformed MIL func main header";
        return false;
    }
    std::string opset = lex.read_ident();
    (void)opset;
    if (!lex.consume('>') || !lex.consume('(')) {
        errOut = "Malformed MIL func main parameter list";
        return false;
    }

    std::vector<std::pair<std::string, MilTypeSpec>> fnInputs;
    std::unordered_map<std::string, MilTypeSpec> symTypes;
    while (!lex.eof() && lex.peek() != ')') {
        MilTypeSpec ts;
        if (!parse_type_spec(lex, ts)) {
            errOut = "Failed to parse MIL input type";
            return false;
        }
        std::string nm = lex.read_ident();
        if (nm.empty()) {
            errOut = "Missing MIL input name";
            return false;
        }
        fnInputs.push_back({nm, ts});
        symTypes[nm] = ts;
        lex.consume(',');
    }
    if (!lex.consume(')') || !lex.consume('{')) {
        errOut = "Expected '{' after MIL func main inputs";
        return false;
    }

    std::vector<PbBuf> opMsgs;
    while (!lex.eof() && lex.peek() != '}') {
        MilTypeSpec outTs;
        if (!parse_type_spec(lex, outTs)) {
            errOut = "Failed to parse MIL op output type at offset " + std::to_string(lex.pos);
            return false;
        }
        std::string outName = lex.read_ident();
        if (outName.empty() || !lex.consume('=')) {
            errOut = "Malformed MIL op assignment for '" + outName + "'";
            return false;
        }
        std::string opType = lex.read_ident();
        if (opType.empty() || !lex.consume('(')) {
            errOut = "Malformed MIL op call '" + opType + "'";
            return false;
        }

        PbBuf opMsg;
        opMsg.f_str(1, opType);

        while (!lex.eof() && lex.peek() != ')') {
            std::string argName = lex.read_ident();
            if (argName.empty() || !lex.consume('=')) {
                errOut = "Malformed MIL arg in op '" + opType + "'";
                return false;
            }
            std::vector<std::string> bindings;
            if (lex.consume('(')) {
                while (!lex.eof() && lex.peek() != ')') {
                    std::string varNm = lex.read_ident();
                    if (varNm.empty()) {
                        errOut = "Malformed tuple binding in op '" + opType + "'";
                        return false;
                    }
                    bindings.push_back(varNm);
                    lex.consume(',');
                }
                if (!lex.consume(')')) {
                    errOut = "Unclosed tuple binding in op '" + opType + "'";
                    return false;
                }
            } else {
                std::string varNm = lex.read_ident();
                if (varNm.empty()) {
                    errOut = "Malformed binding in op '" + opType + "'";
                    return false;
                }
                bindings.push_back(varNm);
            }
            opMsg.f_map_str_buf(2, argName, pb_arg_names(bindings));
            lex.consume(',');
        }
        if (!lex.consume(')')) {
            errOut = "Missing ')' after op '" + opType + "'";
            return false;
        }

        opMsg.f_buf(3, pb_named_value_type(outName, outTs));
        symTypes[outName] = outTs;

        if (lex.consume('[')) {
            while (!lex.eof() && lex.peek() != ']') {
                std::string attrKey = lex.read_ident();
                if (attrKey.empty() || !lex.consume('=')) {
                    errOut = "Malformed attribute in op '" + opType + "'";
                    return false;
                }
                PbBuf attrVal;
                if (!parse_const_value(lex, attrVal)) {
                    errOut = "Failed to parse attribute '" + attrKey + "' in op '" + opType + "' (out='" + outName + "')";
                    return false;
                }
                opMsg.f_map_str_buf(5, attrKey, attrVal);
                lex.consume(',');
            }
            if (!lex.consume(']')) {
                errOut = "Unclosed attribute block in op '" + opType + "'";
                return false;
            }
        }
        if (!lex.consume(';')) {
            errOut = "Missing ';' after op '" + outName + "'";
            return false;
        }
        opMsgs.push_back(std::move(opMsg));
    }

    if (!lex.consume('}') || !lex.consume('-') || !lex.consume('>') || !lex.consume('(')) {
        errOut = "Missing '} -> (...)' return tuple";
        return false;
    }
    std::vector<std::string> outNames;
    while (!lex.eof() && lex.peek() != ')') {
        std::string nm = lex.read_ident();
        if (nm.empty()) {
            errOut = "Malformed return variable name";
            return false;
        }
        outNames.push_back(nm);
        lex.consume(',');
    }
    if (!lex.consume(')')) {
        errOut = "Unclosed return tuple";
        return false;
    }

    PbBuf blk;
    for (const auto &on : outNames) blk.f_str(2, on);
    for (const auto &om : opMsgs) blk.f_buf(3, om);

    PbBuf fn;
    for (const auto &inp : fnInputs) fn.f_buf(1, pb_named_value_type(inp.first, inp.second));
    fn.f_str(2, "CoreML8");
    fn.f_map_str_buf(3, "CoreML8", blk);

    PbBuf prog;
    prog.f_varint(1, 1);
    prog.f_map_str_buf(2, "main", fn);

    PbBuf desc;
    for (const auto &inp : fnInputs) desc.f_buf(1, pb_array_feature_desc(inp.first, inp.second));
    for (const auto &on : outNames) {
        auto it = symTypes.find(on);
        if (it == symTypes.end()) {
            errOut = "Return variable '" + on + "' has unknown type";
            return false;
        }
        desc.f_buf(10, pb_array_feature_desc(on, it->second));
    }

    PbBuf model;
    model.f_varint(1, 9); // CoreML specificationVersion 9 (iOS 18 / CoreML8)
    model.f_buf(2, desc);
    model.f_buf(502, prog);

    outModelBytes = std::move(model.data);
    return true;
}

struct CapturedKernel {
    std::string keyHex;
    std::string milText;
    struct WeightCopy {
        std::string virtualPath;
        std::vector<uint8_t> data;
    };
    std::vector<WeightCopy> weights;
    size_t stateElems = 0;
    size_t cmdElems = 0;
    size_t extInElems = 0;
    size_t auxOutElems = 0;
    bool captured = false;
};

static void capture_hook_cb(const SPMilCaptureInfo *info, void *userCtx) {
    CapturedKernel *dst = (CapturedKernel *)userCtx;
    if (!dst || !info) return;
    dst->keyHex = info->model_key_hex ? info->model_key_hex : "";
    dst->milText.assign(info->mil_text ? info->mil_text : "", info->mil_text_bytes);
    dst->weights.clear();
    for (size_t i = 0; i < info->num_weights; i++) {
        CapturedKernel::WeightCopy wc;
        wc.virtualPath = info->weights[i].virtual_path ? info->weights[i].virtual_path : "";
        if (info->weights[i].data && info->weights[i].size > 0) {
            wc.data.assign(info->weights[i].data, info->weights[i].data + info->weights[i].size);
        }
        dst->weights.push_back(std::move(wc));
    }
    dst->stateElems = info->state_elems_fp16;
    dst->cmdElems = info->cmd_elems_fp16;
    dst->extInElems = info->ext_in_elems_fp16;
    dst->auxOutElems = info->aux_out_elems_fp16;
    dst->captured = true;
}

static std::vector<uint8_t> normalize_mil_fp16_blob_for_mlpackage(const std::vector<uint8_t> &raw) {
    std::vector<uint8_t> out = raw;
    if (out.size() < 128) return out;
    uint32_t hdrVer = 0, hdrType = 0;
    memcpy(&hdrVer, out.data() + 0, sizeof(hdrVer));
    memcpy(&hdrType, out.data() + 4, sizeof(hdrType));
    if (hdrType != 2) return out;

    uint32_t chunkCount = 0;
    size_t off = 64;
    while (off + 64 <= out.size()) {
        uint32_t magic = 0, dtype = 0;
        uint64_t dataBytes = 0, dataOff = 0;
        memcpy(&magic, out.data() + off + 0, sizeof(magic));
        if (magic != 0xDEADBEEFu) break;
        memcpy(&dtype, out.data() + off + 4, sizeof(dtype));
        memcpy(&dataBytes, out.data() + off + 8, sizeof(dataBytes));
        memcpy(&dataOff, out.data() + off + 16, sizeof(dataOff));
        // CoreML MILBlob::BlobDataType::Float16 = 1 (Direct-ANE blobs stamp 2).
        if (dtype == 2) {
            uint32_t fp16Dtype = 1;
            memcpy(out.data() + off + 4, &fp16Dtype, sizeof(fp16Dtype));
        }
        chunkCount++;
        if (dataOff < off + 64 || dataOff > out.size() || dataBytes > out.size() - dataOff) break;
        size_t next = (size_t)(dataOff + dataBytes);
        next = (next + 63u) & ~(size_t)63u;
        if (next <= off) break;
        off = next;
    }
    if (chunkCount > 0) {
        memcpy(out.data() + 0, &chunkCount, sizeof(chunkCount));
    }
    return out;
}

static bool export_and_compile_mlmodelc(
    const CapturedKernel &cap,
    NSString *name,
    NSString *pkgRoot,
    NSString *outModelsDir,
    NSString *finalDirName,
    std::string &outCompiledPath,
    std::string &errOut
) {
    std::vector<uint8_t> modelBytes;
    if (!mil_text_to_coreml_model_bytes(cap.milText.c_str(), modelBytes, errOut)) {
        return false;
    }

    NSFileManager *fm = [NSFileManager defaultManager];
    NSString *pkgPath = [pkgRoot stringByAppendingPathComponent:[name stringByAppendingString:@".mlpackage"]];
    NSString *coremlDir = [pkgPath stringByAppendingPathComponent:@"Data/com.apple.CoreML"];
    NSString *weightsDir = [coremlDir stringByAppendingPathComponent:@"weights"];
    [fm removeItemAtPath:pkgPath error:nil];
    NSError *fsErr = nil;
    if (![fm createDirectoryAtPath:weightsDir withIntermediateDirectories:YES attributes:nil error:&fsErr]) {
        errOut = fsErr ? fsErr.localizedDescription.UTF8String : "Failed to create mlpackage dirs";
        return false;
    }

    NSData *mData = [NSData dataWithBytes:modelBytes.data() length:modelBytes.size()];
    if (![mData writeToFile:[coremlDir stringByAppendingPathComponent:@"model.mlmodel"] atomically:YES]) {
        errOut = "Failed to write model.mlmodel";
        return false;
    }

    for (const auto &w : cap.weights) {
        NSString *vp = [NSString stringWithUTF8String:w.virtualPath.c_str()];
        NSString *rel = [vp stringByReplacingOccurrencesOfString:@"@model_path/" withString:@""];
        NSString *full = [coremlDir stringByAppendingPathComponent:rel];
        [fm createDirectoryAtPath:[full stringByDeletingLastPathComponent] withIntermediateDirectories:YES attributes:nil error:nil];
        std::vector<uint8_t> norm = normalize_mil_fp16_blob_for_mlpackage(w.data);
        NSData *wd = [NSData dataWithBytes:norm.data() length:norm.size()];
        if (![wd writeToFile:full atomically:YES]) {
            errOut = "Failed to write weight blob " + w.virtualPath;
            return false;
        }
    }

    NSMutableDictionary *entries = [NSMutableDictionary dictionary];
    entries[@"00000000-0000-0000-0000-000000000001"] = @{
        @"author": @"com.apple.CoreML",
        @"description": @"CoreML Model Specification",
        @"name": @"model.mlmodel",
        @"path": @"com.apple.CoreML/model.mlmodel"
    };
    if (!cap.weights.empty()) {
        entries[@"00000000-0000-0000-0000-000000000002"] = @{
            @"author": @"com.apple.CoreML",
            @"description": @"CoreML Model Weights",
            @"name": @"weights",
            @"path": @"com.apple.CoreML/weights"
        };
    }
    NSDictionary *manifest = @{
        @"fileFormatVersion": @"1.0.0",
        @"itemInfoEntries": entries,
        @"rootModelIdentifier": @"00000000-0000-0000-0000-000000000001"
    };
    NSData *manJson = [NSJSONSerialization dataWithJSONObject:manifest options:NSJSONWritingPrettyPrinted error:&fsErr];
    if (!manJson || ![manJson writeToFile:[pkgPath stringByAppendingPathComponent:@"Manifest.json"] atomically:YES]) {
        errOut = "Failed to write Manifest.json";
        return false;
    }

    NSTask *task = [[NSTask alloc] init];
    task.executableURL = [NSURL fileURLWithPath:@"/usr/bin/xcrun"];
    task.arguments = @[
        @"coremlcompiler", @"compile", pkgPath, outModelsDir,
        @"--platform", @"iOS", @"--deployment-target", @"26.0"
    ];
    NSPipe *errPipe = [NSPipe pipe];
    NSPipe *outPipe = [NSPipe pipe];
    task.standardOutput = outPipe;
    task.standardError = errPipe;
    if (![task launchAndReturnError:&fsErr]) {
        errOut = fsErr ? fsErr.localizedDescription.UTF8String : "Failed to launch xcrun coremlcompiler";
        return false;
    }
    [task waitUntilExit];
    NSData *errData = [errPipe.fileHandleForReading readDataToEndOfFile];
    NSData *outData = [outPipe.fileHandleForReading readDataToEndOfFile];
    if (task.terminationStatus != 0) {
        NSString *es = [[NSString alloc] initWithData:errData encoding:NSUTF8StringEncoding];
        NSString *os = [[NSString alloc] initWithData:outData encoding:NSUTF8StringEncoding];
        errOut = std::string("coremlcompiler failed: ") + (es ? es.UTF8String : "") + " " + (os ? os.UTF8String : "");
        return false;
    }

    NSString *defaultOut = [outModelsDir stringByAppendingPathComponent:[name stringByAppendingString:@".mlmodelc"]];
    NSString *targetOut = [outModelsDir stringByAppendingPathComponent:finalDirName];
    if (![defaultOut isEqualToString:targetOut]) {
        [fm removeItemAtPath:targetOut error:nil];
        if (![fm moveItemAtPath:defaultOut toPath:targetOut error:&fsErr]) {
            errOut = fsErr ? fsErr.localizedDescription.UTF8String : "Failed to rename .mlmodelc";
            return false;
        }
    }
    outCompiledPath = targetOut.UTF8String;
    return true;
}

static bool check_surface_l00h_and_metal(id<MTLDevice> dev, void *rawSurf, size_t expectedW, size_t expectedH, const char *label) {
    IOSurfaceRef s = (IOSurfaceRef)rawSurf;
    if (!s) {
        printf("    FAIL %s: null IOSurface\n", label);
        return false;
    }
    OSType fmt = IOSurfaceGetPixelFormat(s);
    size_t w = IOSurfaceGetWidth(s);
    size_t h = IOSurfaceGetHeight(s);
    size_t bpr = IOSurfaceGetBytesPerRow(s);
    size_t allocSz = IOSurfaceGetAllocSize(s);
    if (fmt != kCVPixelFormatType_OneComponent16Half || w != expectedW || h != expectedH || bpr != expectedW * 2 || (bpr % 64) != 0) {
        printf("    FAIL %s: fmt=0x%08x (expect 0x%08x) w=%zu/%zu h=%zu/%zu bpr=%zu (expect %zu)\n",
               label, (unsigned)fmt, (unsigned)kCVPixelFormatType_OneComponent16Half, w, expectedW, h, expectedH, bpr, expectedW * 2);
        return false;
    }
    id<MTLBuffer> mbuf = [dev newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(s)
                                                length:allocSz
                                               options:MTLResourceStorageModeShared
                                           deallocator:nil];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                                  width:w
                                                                                 height:h
                                                                              mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> mtex = [dev newTextureWithDescriptor:td iosurface:s plane:0];
    if (!mbuf || !mtex) {
        printf("    FAIL %s: Metal zero-copy failed (buf=%p tex=%p)\n", label, mbuf, mtex);
        return false;
    }
    return true;
}

struct ParityStats {
    float maxAbsDiff = 0.0f;
    double meanAbsDiff = 0.0;
    float maxMag = 0.0f;
    bool allFinite = true;
};

static ParityStats compare_vectors(const std::vector<float> &a, const std::vector<float> &b) {
    ParityStats st;
    size_t n = std::min(a.size(), b.size());
    double sumDiff = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) {
            st.allFinite = false;
            continue;
        }
        float d = fabsf(a[i] - b[i]);
        if (d > st.maxAbsDiff) st.maxAbsDiff = d;
        sumDiff += (double)d;
        st.maxMag = fmaxf(st.maxMag, fmaxf(fabsf(a[i]), fabsf(b[i])));
    }
    st.meanAbsDiff = (n > 0) ? (sumDiff / (double)n) : 0.0;
    return st;
}

} // namespace

int main() {
    @autoreleasepool {
        printf("===========================================================================\n");
        printf("STAR PHYSICS PUBLIC COREML ANE BACKEND VERIFICATION\n");
        printf("===========================================================================\n\n");

        NSFileManager *fm = [NSFileManager defaultManager];
        NSString *tmpRoot = [NSTemporaryDirectory() stringByAppendingPathComponent:
            [NSString stringWithFormat:@"sp_coreml_verify_%d", (int)getpid()]];
        NSString *pkgRoot = [tmpRoot stringByAppendingPathComponent:@"pkgs"];
        NSString *modelsDir = [tmpRoot stringByAppendingPathComponent:@"models"];
        [fm removeItemAtPath:tmpRoot error:nil];
        [fm createDirectoryAtPath:pkgRoot withIntermediateDirectories:YES attributes:nil error:nil];
        [fm createDirectoryAtPath:modelsDir withIntermediateDirectories:YES attributes:nil error:nil];

        auto cleanup = [&]() {
            sp_set_mil_capture_hook(NULL, NULL, false);
            ane_coreml_set_model_dir(NULL);
            ane_register_backend(ane_get_direct_backend());
            [fm removeItemAtPath:tmpRoot error:nil];
        };

        // ---------------------------------------------------------------------
        // [1] Canonical SHA-256 Model Key Determinism & Weight-Order Invariance
        // ---------------------------------------------------------------------
        printf("[1] Testing Canonical SHA-256 Model Key (SP_COREML_V1)...\n");
        {
            const uint8_t dA[] = {1, 2, 3, 4};
            const uint8_t dB[] = {5, 6, 7, 8, 9};
            ANEWeightBlob wAB[2] = {
                {"@model_path/weights/a.bin", dA, sizeof(dA)},
                {"@model_path/weights/b.bin", dB, sizeof(dB)},
            };
            ANEWeightBlob wBA[2] = {wAB[1], wAB[0]};
            SPWeightBlob spAB[2] = {
                {"@model_path/weights/a.bin", dA, sizeof(dA)},
                {"@model_path/weights/b.bin", dB, sizeof(dB)},
            };
            char k1[65] = {0}, k2[65] = {0}, k3[65] = {0}, k4[65] = {0};
            if (!ane_coreml_compute_model_key("program(1.3) { a }", wAB, 2, k1, sizeof(k1)) ||
                !ane_coreml_compute_model_key("program(1.3) { a }", wBA, 2, k2, sizeof(k2)) ||
                !sp_coreml_compute_model_key("program(1.3) { a }", spAB, 2, k3, sizeof(k3)) ||
                !ane_coreml_compute_model_key("program(1.3) { b }", wAB, 2, k4, sizeof(k4))) {
                printf("    FAIL: key computation failed\n");
                cleanup();
                return 1;
            }
            if (strlen(k1) != 64 || strcmp(k1, k2) != 0 || strcmp(k1, k3) != 0 || strcmp(k1, k4) == 0) {
                printf("    FAIL: hash mismatch k1=%s k2=%s k3=%s k4=%s\n", k1, k2, k3, k4);
                cleanup();
                return 1;
            }
            printf("    PASS: 64-hex canonical SHA-256 deterministic & weight-order invariant (%s)\n\n", k1);
        }

        // ---------------------------------------------------------------------
        // [2] Capture Real Star Physics MIL Kernels -> .mlpackage -> .mlmodelc -> MLComputePlan
        // ---------------------------------------------------------------------
        printf("[2] Exporting Real Star Physics MIL Kernels -> coremlcompiler -> MLComputePlan...\n");
        char err[512] = {0};

        // Shared configs for all 3 real kernels (sized above CoreML ANE cost-planner threshold)
        const int WAVE_S = 256;
        const int WET_S = 256;
        const int FOL_H = 128, FOL_W = 128;
        SPFoliageConfig folCfg;
        memset(&folCfg, 0, sizeof(folCfg));
        folCfg.dt = 1.0f / 60.0f;
        folCfg.pond_cx = 0.0f; folCfg.pond_cz = 0.0f;
        folCfg.pond_rx = 4.0f; folCfg.pond_rz = 4.0f;
        folCfg.water_y = 0.0f;
        folCfg.wave_half_extent = 5.0f;
        folCfg.bank_base_y = 0.25f;
        folCfg.bridge_half_x = 1.2f; folCfg.bridge_half_z = 2.0f;
        folCfg.bridge_base_y = 0.5f; folCfg.bridge_arch_y = 0.35f;
        folCfg.world_half_x = 12.0f; folCfg.world_half_z = 12.0f;
        folCfg.air_drag = 0.14f;
        folCfg.water_drift_scale = 0.18f;

        std::vector<SPFoliageSpec> folSpecs((size_t)(FOL_H * FOL_W));
        for (int i = 0; i < FOL_H * FOL_W; i++) {
            float fx = -3.0f + 6.0f * (float)(i % FOL_W) / (float)FOL_W;
            float fz = -3.0f + 6.0f * (float)(i / FOL_W) / (float)FOL_H;
            folSpecs[(size_t)i] = {fx, 2.5f + 0.02f * (float)(i % 17), fz, 0.45f, 0.12f, 2.1f, 0.25f, 0.1f * (float)(i % 31), 6.0f, 0.6f};
        }

        CapturedKernel capWave, capWet, capFol;
        sp_set_mil_capture_hook(capture_hook_cb, &capWave, true);
        (void)sp_create_pond_wave_2d(WAVE_S, 4, 0.996f, 0.22f, 0.12f, 0.08f, err, sizeof(err));
        sp_set_mil_capture_hook(capture_hook_cb, &capWet, true);
        (void)sp_create_wet_body_film_3d(WET_S, 2, 0.18f, 0.015f, 0.65f, err, sizeof(err));
        sp_set_mil_capture_hook(capture_hook_cb, &capFol, true);
        (void)sp_create_foliage_drift_3d(FOL_H, FOL_W, &folCfg, folSpecs.data(), (int)folSpecs.size(), err, sizeof(err));
        sp_set_mil_capture_hook(NULL, NULL, false);

        if (!capWave.captured || !capWet.captured || !capFol.captured) {
            printf("    FAIL: MIL capture hook missed a kernel (wave=%d wet=%d fol=%d)\n",
                   capWave.captured, capWet.captured, capFol.captured);
            cleanup();
            return 1;
        }

        std::string waveCompiled, wetCompiled, folCompiled, errStr;
        // Compile pond_wave and foliage directly as <sha256>.mlmodelc; compile wet_body via manifest mapping to test both lookup paths!
        if (!export_and_compile_mlmodelc(capWave, @"pond_wave_2d", pkgRoot, modelsDir,
                [NSString stringWithFormat:@"%s.mlmodelc", capWave.keyHex.c_str()], waveCompiled, errStr)) {
            printf("    FAIL pond_wave_2d export/compile: %s\n", errStr.c_str());
            cleanup();
            return 1;
        }
        if (!export_and_compile_mlmodelc(capWet, @"wet_body_film_3d", pkgRoot, modelsDir,
                @"wet_body_manifest_target.mlmodelc", wetCompiled, errStr)) {
            printf("    FAIL wet_body_film_3d export/compile: %s\n", errStr.c_str());
            cleanup();
            return 1;
        }
        if (!export_and_compile_mlmodelc(capFol, @"foliage_drift_3d", pkgRoot, modelsDir,
                [NSString stringWithFormat:@"%s.mlmodelc", capFol.keyHex.c_str()], folCompiled, errStr)) {
            printf("    FAIL foliage_drift_3d export/compile: %s\n", errStr.c_str());
            cleanup();
            return 1;
        }

        // Write models_manifest.json mapping capWet.keyHex -> wet_body_manifest_target.mlmodelc
        NSDictionary *manifestObj = @{
            @"models": @{
                [NSString stringWithUTF8String:capWet.keyHex.c_str()]: @{
                    @"canonical_name": @"wet_body_manifest_target",
                    @"mlmodelc": @"wet_body_manifest_target.mlmodelc"
                }
            }
        };
        NSData *manData = [NSJSONSerialization dataWithJSONObject:manifestObj options:NSJSONWritingPrettyPrinted error:nil];
        [manData writeToFile:[modelsDir stringByAppendingPathComponent:@"models_manifest.json"] atomically:YES];

        // Verify 100% Neural Engine placement via MLComputePlan on all 3 compiled kernels
        struct PlanTarget { const char *name; const std::string *path; };
        PlanTarget targets[3] = {
            {"pond_wave_2d", &waveCompiled},
            {"wet_body_film_3d", &wetCompiled},
            {"foliage_drift_3d", &folCompiled},
        };
        for (int i = 0; i < 3; i++) {
            char planMsg[512] = {0};
            if (!sp_coreml_verify_compute_plan(targets[i].path->c_str(), planMsg, sizeof(planMsg))) {
                printf("    FAIL MLComputePlan for %s: %s\n", targets[i].name, planMsg);
                cleanup();
                return 1;
            }
            printf("    %-18s -> %s\n", targets[i].name, planMsg);
        }

        // Verify MLComputePlan rejects both an illegal fp32 erf model AND a tiny CPU-routed model loudly
        {
            CapturedKernel capBad;
            capBad.milText =
                "program(1.3)\n"
                "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}})]\n"
                "{\n"
                "    func main<ios18>(tensor<fp32, [1, 4, 8, 8]> x) {\n"
                "        tensor<fp32, [1, 4, 8, 8]> y = erf(x = x)[name = string(\"bad_erf\")];\n"
                "    } -> (y);\n"
                "}\n";
            std::string badCompiled, badErr;
            if (export_and_compile_mlmodelc(capBad, @"bad_fp32_erf", pkgRoot, modelsDir,
                    @"bad_fp32_erf.mlmodelc", badCompiled, badErr)) {
                char rejectMsg[512] = {0};
                bool unexpectedPass = sp_coreml_verify_compute_plan(badCompiled.c_str(), rejectMsg, sizeof(rejectMsg));
                if (unexpectedPass) {
                    printf("    FAIL: MLComputePlan unexpectedly accepted fp32 erf: %s\n", rejectMsg);
                    cleanup();
                    return 1;
                }
                printf("    bad_fp32_erf       -> REJECTED AS EXPECTED: %s\n", rejectMsg);
            } else {
                printf("    bad_fp32_erf       -> REJECTED AT COMPILE AS EXPECTED\n");
            }

            CapturedKernel capTinyCpu;
            capTinyCpu.milText =
                "program(1.3)\n"
                "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}})]\n"
                "{\n"
                "    func main<ios18>(tensor<fp16, [1, 1, 1, 32]> x) {\n"
                "        fp16 c = const()[name = string(\"c\"), val = fp16(1.0)];\n"
                "        tensor<fp16, [1, 1, 1, 32]> y = add(x = x, y = c)[name = string(\"tiny_add\")];\n"
                "    } -> (y);\n"
                "}\n";
            std::string tinyCompiled, tinyErr;
            if (!export_and_compile_mlmodelc(capTinyCpu, @"tiny_cpu_add", pkgRoot, modelsDir,
                    @"tiny_cpu_add.mlmodelc", tinyCompiled, tinyErr)) {
                printf("    FAIL: tiny_cpu_add compile failed: %s\n", tinyErr.c_str());
                cleanup();
                return 1;
            }
            char tinyMsg[512] = {0};
            if (sp_coreml_verify_compute_plan(tinyCompiled.c_str(), tinyMsg, sizeof(tinyMsg))) {
                printf("    FAIL: MLComputePlan unexpectedly accepted CPU-placed tiny_cpu_add: %s\n", tinyMsg);
                cleanup();
                return 1;
            }
            printf("    tiny_cpu_add       -> REJECTED AS EXPECTED: %s\n", tinyMsg);
        }
        printf("    PASS: All 3 real Star Physics models compiled & proven 100%% ANE!\n\n");

        // ---------------------------------------------------------------------
        // [3] Compile Direct ANE Baseline Kernels (g_directBackend)
        // ---------------------------------------------------------------------
        printf("[3] Compiling Direct ANE Baseline vs Public CoreML ANE Backend...\n");
        if (!ane_register_backend(ane_get_direct_backend())) {
            printf("    FAIL: Direct ANE backend unavailable\n");
            cleanup();
            return 1;
        }
        SPKernel *waveDirect = sp_create_pond_wave_2d(WAVE_S, 4, 0.996f, 0.22f, 0.12f, 0.08f, err, sizeof(err));
        SPKernel *wetDirect  = sp_create_wet_body_film_3d(WET_S, 2, 0.18f, 0.015f, 0.65f, err, sizeof(err));
        SPKernel *folDirect  = sp_create_foliage_drift_3d(FOL_H, FOL_W, &folCfg, folSpecs.data(), (int)folSpecs.size(), err, sizeof(err));
        if (!waveDirect || !wetDirect || !folDirect) {
            printf("    FAIL Direct ANE compile: %s\n", err);
            sp_destroy_kernel(waveDirect);
            sp_destroy_kernel(wetDirect);
            sp_destroy_kernel(folDirect);
            cleanup();
            return 1;
        }

        // Switch active backend explicitly to public CoreML ANE backend
        sp_coreml_set_model_dir(modelsDir.UTF8String);
        ane_coreml_set_verify_on_load(true);
        if (!ane_register_backend(ane_get_coreml_backend())) {
            ANERuntimeCaps c = ane_get_runtime_caps();
            printf("    FAIL: CoreML ANE backend init failed: %s\n", c.diagnostic);
            sp_destroy_kernel(waveDirect);
            sp_destroy_kernel(wetDirect);
            sp_destroy_kernel(folDirect);
            cleanup();
            return 1;
        }
        ANERuntimeCaps coreCaps = ane_get_runtime_caps();
        ANEHardwareInfo coreHw = ane_query_hardware_info();
        printf("    Active backend : %s | %s\n", ane_get_active_backend_name(), coreCaps.diagnostic);
        printf("    Hardware info  : hasANE=%d numANEs=%d cores=%d arch=%s\n",
               coreHw.hasANE ? 1 : 0, coreHw.numANEs, coreHw.numANECores, coreHw.architecture);
        if (!coreCaps.frameworkLoaded || !coreCaps.hwFencesSupported || coreCaps.hwFenceFallbackActive || !coreHw.hasANE || coreHw.numANECores <= 0) {
            printf("    FAIL: Unexpected CoreML ANE caps/hw info\n");
            cleanup();
            return 1;
        }

        // Fail-closed test on CoreML backend (missing .mlmodelc must fail loudly)
        char fcMsg[256] = {0};
        if (!sp_verify_fail_closed(fcMsg, sizeof(fcMsg))) {
            printf("    FAIL: CoreML fail-closed gate failed: %s\n", fcMsg);
            cleanup();
            return 1;
        }
        printf("    Fail-closed    : %s\n", fcMsg);

        SPKernel *waveCoreML = sp_create_pond_wave_2d(WAVE_S, 4, 0.996f, 0.22f, 0.12f, 0.08f, err, sizeof(err));
        SPKernel *wetCoreML  = sp_create_wet_body_film_3d(WET_S, 2, 0.18f, 0.015f, 0.65f, err, sizeof(err));
        SPKernel *folCoreML  = sp_create_foliage_drift_3d(FOL_H, FOL_W, &folCfg, folSpecs.data(), (int)folSpecs.size(), err, sizeof(err));
        if (!waveCoreML || !wetCoreML || !folCoreML) {
            printf("    FAIL CoreML ANE load: %s\n", err);
            sp_destroy_kernel(waveCoreML); sp_destroy_kernel(wetCoreML); sp_destroy_kernel(folCoreML);
            sp_destroy_kernel(waveDirect); sp_destroy_kernel(wetDirect); sp_destroy_kernel(folDirect);
            cleanup();
            return 1;
        }
        printf("    PASS: Loaded all 3 kernels on g_coreMLANEBackend (direct + manifest lookup)!\n\n");

        // ---------------------------------------------------------------------
        // [4] Zero-Copy L00h IOSurface + Metal Buffer & Texture Binding Proof
        // ---------------------------------------------------------------------
        printf("[4] Verifying Zero-Copy 2D 'L00h' IOSurface + Metal Buffer/Texture Views...\n");
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            printf("    FAIL: No Metal device available\n");
            cleanup();
            return 1;
        }
        void *wA = NULL, *wB = NULL, *fA = NULL, *fB = NULL, *wetA = NULL, *wetB = NULL;
        int idxTmp = 0;
        sp_get_zero_copy_iosurfaces(waveCoreML, &wA, &wB, &idxTmp);
        sp_get_zero_copy_iosurfaces(wetCoreML, &wetA, &wetB, &idxTmp);
        sp_get_zero_copy_iosurfaces(folCoreML, &fA, &fB, &idxTmp);
        void *fAux = sp_get_aux_output_surface(folCoreML);

        if (!check_surface_l00h_and_metal(dev, wA, WAVE_S, (size_t)5 * WAVE_S, "pond_wave surfA") ||
            !check_surface_l00h_and_metal(dev, wB, WAVE_S, (size_t)5 * WAVE_S, "pond_wave surfB") ||
            !check_surface_l00h_and_metal(dev, wetA, WET_S, (size_t)8 * WET_S, "wet_body surfA") ||
            !check_surface_l00h_and_metal(dev, fA, FOL_W, (size_t)8 * FOL_H, "foliage surfA") ||
            !check_surface_l00h_and_metal(dev, fAux, 32, 1, "foliage auxOut")) {
            cleanup();
            return 1;
        }
        printf("    PASS: All CoreML state & aux surfaces are 64B-aligned 2D 'L00h' with zero-copy Metal views!\n\n");

        // ---------------------------------------------------------------------
        // [5] Numerical Parity: g_coreMLANEBackend vs g_directBackend (Sync)
        // ---------------------------------------------------------------------
        printf("[5] Running Side-by-Side Sync Numerical Parity (16 steps each)...\n");

        // 5a. wet_body_film_3d
        std::vector<float> wetInit((size_t)8 * WET_S * WET_S, 0.0f);
        for (int y = 0; y < WET_S; y++) {
            for (int x = 0; x < WET_S; x++) {
                size_t cell = (size_t)y * WET_S + (size_t)x;
                float dx = (float)(x - WET_S / 2);
                float dy = (float)(y - WET_S / 3);
                wetInit[0 * WET_S * WET_S + cell] = 1.4f * expf(-(dx * dx + dy * dy) / 36.0f);
                wetInit[3 * WET_S * WET_S + cell] = 0.65f; // slope
                wetInit[4 * WET_S * WET_S + cell] = 0.25f; // rough
                wetInit[5 * WET_S * WET_S + cell] = 0.20f; // temp
            }
        }
        sp_write_state_f32(wetDirect, wetInit.data(), wetInit.size());
        sp_write_state_f32(wetCoreML, wetInit.data(), wetInit.size());
        double wetDirectUs = 0.0, wetCoreMLUs = 0.0;
        for (int s = 0; s < 16; s++) {
            double uD = sp_step(wetDirect, err, sizeof(err));
            double uC = sp_step(wetCoreML, err, sizeof(err));
            if (uD < 0.0 || uC < 0.0) {
                printf("    FAIL wet_body step %d: %s\n", s, err);
                cleanup();
                return 1;
            }
            wetDirectUs += uD;
            wetCoreMLUs += uC;
        }
        std::vector<float> wetOutD(wetInit.size()), wetOutC(wetInit.size());
        sp_read_state_f32(wetDirect, wetOutD.data(), wetOutD.size());
        sp_read_state_f32(wetCoreML, wetOutC.data(), wetOutC.size());
        ParityStats wetPar = compare_vectors(wetOutD, wetOutC);
        printf("    wet_body_film_3d : maxDiff=%.6f MAE=%.7f maxMag=%.3f | direct=%.1f us coreml=%.1f us\n",
               wetPar.maxAbsDiff, wetPar.meanAbsDiff, wetPar.maxMag, wetDirectUs / 16.0, wetCoreMLUs / 16.0);
        if (!wetPar.allFinite || wetPar.maxMag < 0.1f || wetPar.maxAbsDiff > 0.01f) {
            printf("    FAIL wet_body_film_3d parity!\n");
            cleanup();
            return 1;
        }

        // 5b. Linked foliage_drift_3d -> pond_wave_2d (tests b_cmd + b_aux -> c_ext zero-copy chaining!)
        if (!sp_link_kernels(folDirect, waveDirect) || !sp_link_kernels(folCoreML, waveCoreML)) {
            printf("    FAIL sp_link_kernels(foliage -> pond_wave)\n");
            cleanup();
            return 1;
        }

        std::vector<float> folInit((size_t)8 * FOL_H * FOL_W, 0.0f);
        for (int i = 0; i < FOL_H * FOL_W; i++) {
            folInit[0 * FOL_H * FOL_W + (size_t)i] = folSpecs[(size_t)i].spawn_x;
            folInit[1 * FOL_H * FOL_W + (size_t)i] = folSpecs[(size_t)i].spawn_y;
            folInit[2 * FOL_H * FOL_W + (size_t)i] = folSpecs[(size_t)i].spawn_z;
            folInit[7 * FOL_H * FOL_W + (size_t)i] = 1.0f;
        }
        std::vector<float> waveInit((size_t)5 * WAVE_S * WAVE_S, 0.0f);
        for (int y = 0; y < WAVE_S; y++) {
            for (int x = 0; x < WAVE_S; x++) {
                size_t cell = (size_t)y * WAVE_S + (size_t)x;
                bool border = (x < 2 || x >= WAVE_S - 2 || y < 2 || y >= WAVE_S - 2);
                waveInit[2 * WAVE_S * WAVE_S + cell] = border ? 0.0f : 1.0f;
                float dx = (float)(x - WAVE_S / 2);
                float dy = (float)(y - WAVE_S / 2);
                float bump = 0.45f * expf(-(dx * dx + dy * dy) / 14.0f);
                waveInit[0 * WAVE_S * WAVE_S + cell] = bump;
                waveInit[1 * WAVE_S * WAVE_S + cell] = bump;
            }
        }
        sp_write_state_f32(folDirect, folInit.data(), folInit.size());
        sp_write_state_f32(folCoreML, folInit.data(), folInit.size());
        sp_write_state_f32(waveDirect, waveInit.data(), waveInit.size());
        sp_write_state_f32(waveCoreML, waveInit.data(), waveInit.size());

        SPCommandPacket cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.dt_scale = 1.0f;
        cmd.blast_x = 0.15f; cmd.blast_y = -0.10f;
        cmd.blast_power = 0.12f; cmd.blast_radius = 0.10f;
        cmd.quake_amp = 0.06f; cmd.quake_phase = 1.25f;
        cmd.wind_x = 0.35f; cmd.wind_y = 0.05f; cmd.wind_z = -0.18f;

        double folDirectUs = 0.0, folCoreMLUs = 0.0, waveDirectUs = 0.0, waveCoreMLUs = 0.0;
        for (int s = 0; s < 16; s++) {
            cmd.quake_phase = 1.25f + 0.15f * (float)s;
            sp_write_cmd(folDirect, &cmd);
            sp_write_cmd(folCoreML, &cmd);
            sp_write_cmd(waveDirect, &cmd);
            sp_write_cmd(waveCoreML, &cmd);
            double ufD = sp_step(folDirect, err, sizeof(err));
            double ufC = sp_step(folCoreML, err, sizeof(err));
            double uwD = sp_step(waveDirect, err, sizeof(err));
            double uwC = sp_step(waveCoreML, err, sizeof(err));
            if (ufD < 0.0 || ufC < 0.0 || uwD < 0.0 || uwC < 0.0) {
                printf("    FAIL linked step %d: %s\n", s, err);
                cleanup();
                return 1;
            }
            folDirectUs += ufD; folCoreMLUs += ufC;
            waveDirectUs += uwD; waveCoreMLUs += uwC;
        }

        std::vector<float> folOutD(folInit.size()), folOutC(folInit.size());
        std::vector<float> auxOutD(32), auxOutC(32);
        std::vector<float> waveOutD(waveInit.size()), waveOutC(waveInit.size());
        sp_read_state_f32(folDirect, folOutD.data(), folOutD.size());
        sp_read_state_f32(folCoreML, folOutC.data(), folOutC.size());
        sp_read_aux_output_f32(folDirect, auxOutD.data(), auxOutD.size());
        sp_read_aux_output_f32(folCoreML, auxOutC.data(), auxOutC.size());
        sp_read_state_f32(waveDirect, waveOutD.data(), waveOutD.size());
        sp_read_state_f32(waveCoreML, waveOutC.data(), waveOutC.size());

        ParityStats folPar = compare_vectors(folOutD, folOutC);
        ParityStats auxPar = compare_vectors(auxOutD, auxOutC);
        ParityStats wavePar = compare_vectors(waveOutD, waveOutC);
        printf("    foliage_drift_3d : maxDiff=%.6f MAE=%.7f maxMag=%.3f | direct=%.1f us coreml=%.1f us\n",
               folPar.maxAbsDiff, folPar.meanAbsDiff, folPar.maxMag, folDirectUs / 16.0, folCoreMLUs / 16.0);
        printf("    foliage b_aux    : maxDiff=%.6f MAE=%.7f maxMag=%.3f\n",
               auxPar.maxAbsDiff, auxPar.meanAbsDiff, auxPar.maxMag);
        printf("    pond_wave_2d     : maxDiff=%.6f MAE=%.7f maxMag=%.3f | direct=%.1f us coreml=%.1f us\n",
               wavePar.maxAbsDiff, wavePar.meanAbsDiff, wavePar.maxMag, waveDirectUs / 16.0, waveCoreMLUs / 16.0);
        if (!folPar.allFinite || folPar.maxMag < 0.5f || folPar.maxAbsDiff > 0.02f ||
            !auxPar.allFinite || auxPar.maxAbsDiff > 0.02f ||
            !wavePar.allFinite || wavePar.maxMag < 0.05f || wavePar.maxAbsDiff > 0.02f) {
            printf("    FAIL foliage/pond_wave parity!\n");
            cleanup();
            return 1;
        }
        printf("    PASS: Sync CoreML ANE matches Direct ANE across all 3 kernels!\n\n");

        // ---------------------------------------------------------------------
        // [6] Async MTLSharedEventListener + Per-Lane Serial GCD + 0 CPU State Locks
        // ---------------------------------------------------------------------
        printf("[6] Running 20-Frame Async Metal SharedEvent Chaining (target: 0 CPU state locks)...\n");
        sp_write_state_f32(folDirect, folInit.data(), folInit.size());
        sp_write_state_f32(folCoreML, folInit.data(), folInit.size());
        sp_write_state_f32(waveDirect, waveInit.data(), waveInit.size());
        sp_write_state_f32(waveCoreML, waveInit.data(), waveInit.size());
        sp_write_state_f32(wetDirect, wetInit.data(), wetInit.size());
        sp_write_state_f32(wetCoreML, wetInit.data(), wetInit.size());

        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLSharedEvent> evLane0 = [dev newSharedEvent];
        id<MTLSharedEvent> evLane1 = [dev newSharedEvent];
        id<MTLSharedEvent> evGpu = [dev newSharedEvent];
        uint64_t seq0 = 0, seq1 = 0, gpuSeq = 0;

        sp_reset_cpu_state_lock_count();

        // Standard triple-buffered Metal frame pacing (max 3 frames in flight, matching ANE_CMD_RING_SIZE >= 3)
        dispatch_semaphore_t inFlightSem = dispatch_semaphore_create(3);
        const int asyncFrames = 20;
        for (int f = 0; f < asyncFrames; f++) {
            dispatch_semaphore_wait(inFlightSem, DISPATCH_TIME_FOREVER);

            cmd.quake_phase = 0.5f + 0.1f * (float)f;
            cmd.blast_power = (f == 5) ? 0.18f : 0.04f;
            sp_write_cmd(folCoreML, &cmd);
            sp_write_cmd(waveCoreML, &cmd);

            // Lane 0: foliage -> pond_wave chained sequentially on evLane0 (waits on prev GPU frame)
            if (!sp_step_async_chain_metal(folCoreML, 1, (__bridge void *)evLane0, &seq0,
                    gpuSeq > 0 ? (__bridge void *)evGpu : NULL, gpuSeq, err, sizeof(err))) {
                printf("    FAIL async fol frame %d: %s\n", f, err);
                cleanup();
                return 1;
            }
            if (!sp_step_async_chain_metal(waveCoreML, 1, (__bridge void *)evLane0, &seq0, NULL, 0, err, sizeof(err))) {
                printf("    FAIL async wave frame %d: %s\n", f, err);
                cleanup();
                return 1;
            }
            // Lane 1: wet_body concurrently on evLane1
            if (!sp_step_async_chain_metal(wetCoreML, 1, (__bridge void *)evLane1, &seq1,
                    gpuSeq > 0 ? (__bridge void *)evGpu : NULL, gpuSeq, err, sizeof(err))) {
                printf("    FAIL async wet frame %d: %s\n", f, err);
                cleanup();
                return 1;
            }

            id<MTLCommandBuffer> cb = [q commandBuffer];
            [cb encodeWaitForEvent:evLane0 value:seq0];
            [cb encodeWaitForEvent:evLane1 value:seq1];
            gpuSeq++;
            [cb encodeSignalEvent:evGpu value:gpuSeq];
            [cb addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull completed) {
                (void)completed;
                dispatch_semaphore_signal(inFlightSem);
            }];
            [cb commit];
        }

        uint64_t locksDuringAsync = sp_get_cpu_state_lock_count();

        id<MTLCommandBuffer> drain = [q commandBuffer];
        [drain encodeWaitForEvent:evGpu value:gpuSeq];
        [drain commit];
        [drain waitUntilCompleted];

        // Run identical 20-frame sequence on Direct ANE for exact async parity check
        for (int f = 0; f < asyncFrames; f++) {
            cmd.quake_phase = 0.5f + 0.1f * (float)f;
            cmd.blast_power = (f == 5) ? 0.18f : 0.04f;
            sp_write_cmd(folDirect, &cmd);
            sp_write_cmd(waveDirect, &cmd);
            sp_step(folDirect, err, sizeof(err));
            sp_step(waveDirect, err, sizeof(err));
            sp_step(wetDirect, err, sizeof(err));
        }

        sp_read_state_f32(waveDirect, waveOutD.data(), waveOutD.size());
        sp_read_state_f32(waveCoreML, waveOutC.data(), waveOutC.size());
        sp_read_state_f32(wetDirect, wetOutD.data(), wetOutD.size());
        sp_read_state_f32(wetCoreML, wetOutC.data(), wetOutC.size());
        ParityStats asyncWavePar = compare_vectors(waveOutD, waveOutC);
        ParityStats asyncWetPar = compare_vectors(wetOutD, wetOutC);

        printf("    CPU state locks over %d async frames : %llu (target: 0)\n",
               asyncFrames, (unsigned long long)locksDuringAsync);
        printf("    Async lane0 wave parity : maxDiff=%.6f MAE=%.7f maxMag=%.3f\n",
               asyncWavePar.maxAbsDiff, asyncWavePar.meanAbsDiff, asyncWavePar.maxMag);
        printf("    Async lane1 wet  parity : maxDiff=%.6f MAE=%.7f maxMag=%.3f\n",
               asyncWetPar.maxAbsDiff, asyncWetPar.meanAbsDiff, asyncWetPar.maxMag);

        if (locksDuringAsync != 0 ||
            !asyncWavePar.allFinite || asyncWavePar.maxAbsDiff > 0.02f ||
            !asyncWetPar.allFinite || asyncWetPar.maxAbsDiff > 0.01f) {
            printf("    FAIL: Async zero-lock / parity assertion failed!\n");
            cleanup();
            return 1;
        }
        printf("    PASS: 0 CPU state locks + exact 2-lane async Metal SharedEvent parity verified!\n\n");

        sp_destroy_kernel(waveCoreML);
        sp_destroy_kernel(wetCoreML);
        sp_destroy_kernel(folCoreML);
        sp_destroy_kernel(waveDirect);
        sp_destroy_kernel(wetDirect);
        sp_destroy_kernel(folDirect);
        cleanup();

        printf("ALL COREML PUBLIC ANE BACKEND VERIFICATION GATES PASSED!\n");
        return 0;
    }
}
