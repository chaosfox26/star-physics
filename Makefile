CXX = clang++
CXXFLAGS = -Os -flto=thin -std=c++17 -fobjc-arc -Wall -Wno-unused-parameter
LDFLAGS = -Wl,-dead_strip -Wl,-dead_strip_dylibs -Wl,-x
FRAMEWORKS_CORE = -framework Foundation -framework IOSurface -framework IOKit
FRAMEWORKS_APP = $(FRAMEWORKS_CORE) -framework Cocoa -framework QuartzCore -framework Metal

ENGINE_SRCS = engine/ane_direct.mm engine/physics_mil_compiler.mm

all: verify app

verify: tests/verify_ane_only
	./tests/verify_ane_only

tests/verify_ane_only: $(ENGINE_SRCS) tests/verify_ane_only.mm
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS_CORE) $(ENGINE_SRCS) tests/verify_ane_only.mm -o tests/verify_ane_only

bench-offload: tests/bench_gpu_offload
	./tests/bench_gpu_offload

tests/bench_gpu_offload: $(ENGINE_SRCS) tests/bench_gpu_offload.mm
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS_CORE) -framework Metal $(ENGINE_SRCS) tests/bench_gpu_offload.mm -o tests/bench_gpu_offload

verify-full: tests/verify_full_suite
	./tests/verify_full_suite

tests/verify_full_suite: $(ENGINE_SRCS) tests/verify_full_suite.mm
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS_CORE) $(ENGINE_SRCS) tests/verify_full_suite.mm -o tests/verify_full_suite

verify-gameplay: tests/verify_gameplay_ane
	./tests/verify_gameplay_ane

tests/verify_gameplay_ane: $(ENGINE_SRCS) tests/verify_gameplay_ane.mm
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS_CORE) $(ENGINE_SRCS) tests/verify_gameplay_ane.mm -o tests/verify_gameplay_ane

verify-obb: tests/verify_obb_3d
	./tests/verify_obb_3d

tests/verify_obb_3d: $(ENGINE_SRCS) tests/verify_obb_3d.mm
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS_CORE) $(ENGINE_SRCS) tests/verify_obb_3d.mm -o tests/verify_obb_3d

verify-trimesh: tests/verify_trimesh_capsule
	./tests/verify_trimesh_capsule

tests/verify_trimesh_capsule: $(ENGINE_SRCS) tests/verify_trimesh_capsule.mm
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS_CORE) $(ENGINE_SRCS) tests/verify_trimesh_capsule.mm -o tests/verify_trimesh_capsule

app: ANEPhysics.app/Contents/MacOS/ANEPhysics

ANEPhysics.app/Contents/MacOS/ANEPhysics: $(ENGINE_SRCS) app/ANEPhysicsApp.mm
	mkdir -p ANEPhysics.app/Contents/MacOS
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS_APP) $(ENGINE_SRCS) app/ANEPhysicsApp.mm -o ANEPhysics.app/Contents/MacOS/ANEPhysics
	printf '%s\n' \
	  '<?xml version="1.0" encoding="UTF-8"?>' \
	  '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">' \
	  '<plist version="1.0"><dict>' \
	  '<key>CFBundleExecutable</key><string>ANEPhysics</string>' \
	  '<key>CFBundleIdentifier</key><string>com.local.anephysics</string>' \
	  '<key>CFBundleName</key><string>ANEPhysics</string>' \
	  '<key>CFBundlePackageType</key><string>APPL</string>' \
	  '<key>NSHighResolutionCapable</key><true/>' \
	  '</dict></plist>' > ANEPhysics.app/Contents/Info.plist

install: app
	rm -rf /Applications/ANEPhysics.app
	mv ANEPhysics.app /Applications/ANEPhysics.app

clean:
	rm -rf tests/verify_ane_only tests/verify_full_suite tests/verify_gameplay_ane tests/verify_obb_3d tests/verify_trimesh_capsule tests/bench_gpu_offload tests/direct_ane_smoke ANEPhysics.app

.PHONY: all verify bench-offload verify-full verify-gameplay verify-obb verify-trimesh app install clean
