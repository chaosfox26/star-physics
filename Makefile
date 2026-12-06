CC = clang
CXX = clang++
CXXFLAGS = -Os -flto=thin -std=c++17 -fobjc-arc -mmacosx-version-min=27.0 -Wall -Wno-unused-parameter
LDFLAGS = -Wl,-dead_strip -Wl,-dead_strip_dylibs -Wl,-x
FRAMEWORKS_CORE = -framework Foundation -framework IOSurface -framework IOKit
FRAMEWORKS_COREML = -framework Foundation -framework IOSurface -framework CoreML -framework CoreVideo -framework Metal
FRAMEWORKS_APP = $(FRAMEWORKS_CORE) -framework Cocoa -framework QuartzCore -framework Metal

IOS_CXX = xcrun --sdk iphoneos clang++
IOS_AR = xcrun --sdk iphoneos ar
IOS_CXXFLAGS = -arch arm64 -miphoneos-version-min=26.0 -Os -flto=thin -std=c++17 -fobjc-arc -Wall -Wno-unused-parameter

ENGINE_HDRS = engine/ane_direct.h engine/ane_backend_internal.h engine/physics_mil_compiler.h engine/physics_mil_common.h
MIL_SRCS = engine/physics_mil_classic.mm engine/physics_mil_geometry.mm engine/physics_mil_continuum.mm engine/physics_mil_wet_audio.mm engine/physics_mil_moonshots.mm engine/physics_mil_character_combat.mm engine/physics_mil_weather_ecosystem.mm
ENGINE_SRCS = engine/ane_direct.mm $(MIL_SRCS)
SDK_SRCS = $(ENGINE_SRCS) engine/star_physics.mm
SDK_COREML_SRCS = $(SDK_SRCS) engine/ane_coreml_ios.mm

all: lib verify app

lib: build/libstarphysics.a

lib-ios: build/ios/libstarphysics_ios.a

build/libstarphysics.a: $(SDK_COREML_SRCS) $(ENGINE_HDRS) include/star_physics.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -c engine/ane_direct.mm -o build/ane_direct.o
	$(CXX) $(CXXFLAGS) -c engine/ane_coreml_ios.mm -o build/ane_coreml_ios.o
	$(CXX) $(CXXFLAGS) -c engine/physics_mil_classic.mm -o build/physics_mil_classic.o
	$(CXX) $(CXXFLAGS) -c engine/physics_mil_geometry.mm -o build/physics_mil_geometry.o
	$(CXX) $(CXXFLAGS) -c engine/physics_mil_continuum.mm -o build/physics_mil_continuum.o
	$(CXX) $(CXXFLAGS) -c engine/physics_mil_wet_audio.mm -o build/physics_mil_wet_audio.o
	$(CXX) $(CXXFLAGS) -c engine/physics_mil_moonshots.mm -o build/physics_mil_moonshots.o
	$(CXX) $(CXXFLAGS) -c engine/physics_mil_character_combat.mm -o build/physics_mil_character_combat.o
	$(CXX) $(CXXFLAGS) -c engine/physics_mil_weather_ecosystem.mm -o build/physics_mil_weather_ecosystem.o
	$(CXX) $(CXXFLAGS) -c engine/star_physics.mm -o build/star_physics.o
	rm -f build/libstarphysics.a.tmp
	ar rcs build/libstarphysics.a.tmp build/ane_direct.o build/ane_coreml_ios.o build/physics_mil_classic.o build/physics_mil_geometry.o build/physics_mil_continuum.o build/physics_mil_wet_audio.o build/physics_mil_moonshots.o build/physics_mil_character_combat.o build/physics_mil_weather_ecosystem.o build/star_physics.o
	mv -f build/libstarphysics.a.tmp build/libstarphysics.a
	rm -f build/*.o

build/ios/libstarphysics_ios.a: $(SDK_COREML_SRCS) $(ENGINE_HDRS) include/star_physics.h
	mkdir -p build/ios
	$(IOS_CXX) $(IOS_CXXFLAGS) -c engine/ane_direct.mm -o build/ios/ane_direct.o
	$(IOS_CXX) $(IOS_CXXFLAGS) -c engine/ane_coreml_ios.mm -o build/ios/ane_coreml_ios.o
	$(IOS_CXX) $(IOS_CXXFLAGS) -c engine/physics_mil_classic.mm -o build/ios/physics_mil_classic.o
	$(IOS_CXX) $(IOS_CXXFLAGS) -c engine/physics_mil_geometry.mm -o build/ios/physics_mil_geometry.o
	$(IOS_CXX) $(IOS_CXXFLAGS) -c engine/physics_mil_continuum.mm -o build/ios/physics_mil_continuum.o
	$(IOS_CXX) $(IOS_CXXFLAGS) -c engine/physics_mil_wet_audio.mm -o build/ios/physics_mil_wet_audio.o
	$(IOS_CXX) $(IOS_CXXFLAGS) -c engine/physics_mil_moonshots.mm -o build/ios/physics_mil_moonshots.o
	$(IOS_CXX) $(IOS_CXXFLAGS) -c engine/physics_mil_character_combat.mm -o build/ios/physics_mil_character_combat.o
	$(IOS_CXX) $(IOS_CXXFLAGS) -c engine/physics_mil_weather_ecosystem.mm -o build/ios/physics_mil_weather_ecosystem.o
	$(IOS_CXX) $(IOS_CXXFLAGS) -c engine/star_physics.mm -o build/ios/star_physics.o
	rm -f build/ios/libstarphysics_ios.a.tmp
	$(IOS_AR) rcs build/ios/libstarphysics_ios.a.tmp build/ios/ane_direct.o build/ios/ane_coreml_ios.o build/ios/physics_mil_classic.o build/ios/physics_mil_geometry.o build/ios/physics_mil_continuum.o build/ios/physics_mil_wet_audio.o build/ios/physics_mil_moonshots.o build/ios/physics_mil_character_combat.o build/ios/physics_mil_weather_ecosystem.o build/ios/star_physics.o
	mv -f build/ios/libstarphysics_ios.a.tmp build/ios/libstarphysics_ios.a
	rm -f build/ios/*.o

verify-sdk: build/libstarphysics.a tests/verify_c_sdk.c
	$(CC) -Os -flto=thin -std=c11 -mmacosx-version-min=27.0 -Wall -Wno-unused-parameter $(LDFLAGS) tests/verify_c_sdk.c build/libstarphysics.a -lc++ -lobjc $(FRAMEWORKS_CORE) -o tests/verify_c_sdk
	./tests/verify_c_sdk

verify: tests/verify_ane_only
	./tests/verify_ane_only

tests/verify_ane_only: $(ENGINE_SRCS) $(ENGINE_HDRS) tests/verify_ane_only.mm
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS_CORE) $(ENGINE_SRCS) tests/verify_ane_only.mm -o tests/verify_ane_only

bench-offload: tests/bench_gpu_offload
	./tests/bench_gpu_offload

tests/bench_gpu_offload: $(ENGINE_SRCS) $(ENGINE_HDRS) tests/bench_gpu_offload.mm
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS_CORE) -framework Metal $(ENGINE_SRCS) tests/bench_gpu_offload.mm -o tests/bench_gpu_offload

verify-full: tests/verify_full_suite
	./tests/verify_full_suite

tests/verify_full_suite: $(ENGINE_SRCS) $(ENGINE_HDRS) tests/verify_full_suite.mm
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS_CORE) $(ENGINE_SRCS) tests/verify_full_suite.mm -o tests/verify_full_suite

verify-gameplay: tests/verify_gameplay_ane
	./tests/verify_gameplay_ane

tests/verify_gameplay_ane: $(ENGINE_SRCS) $(ENGINE_HDRS) tests/verify_gameplay_ane.mm
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS_CORE) $(ENGINE_SRCS) tests/verify_gameplay_ane.mm -o tests/verify_gameplay_ane

verify-obb: tests/verify_obb_3d
	./tests/verify_obb_3d

tests/verify_obb_3d: $(ENGINE_SRCS) $(ENGINE_HDRS) tests/verify_obb_3d.mm
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS_CORE) $(ENGINE_SRCS) tests/verify_obb_3d.mm -o tests/verify_obb_3d

verify-trimesh: tests/verify_trimesh_capsule
	./tests/verify_trimesh_capsule

tests/verify_trimesh_capsule: $(ENGINE_SRCS) $(ENGINE_HDRS) tests/verify_trimesh_capsule.mm
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS_CORE) $(ENGINE_SRCS) tests/verify_trimesh_capsule.mm -o tests/verify_trimesh_capsule

verify-particles: tests/verify_massive_particles
	./tests/verify_massive_particles

tests/verify_massive_particles: $(ENGINE_SRCS) $(ENGINE_HDRS) tests/verify_massive_particles.mm
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS_CORE) $(ENGINE_SRCS) tests/verify_massive_particles.mm -o tests/verify_massive_particles

verify-flagship: tests/verify_star_sdk_solvers
	./tests/verify_star_sdk_solvers

tests/verify_star_sdk_solvers: $(ENGINE_SRCS) $(ENGINE_HDRS) tests/verify_star_sdk_solvers.mm
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS_CORE) $(ENGINE_SRCS) tests/verify_star_sdk_solvers.mm -o tests/verify_star_sdk_solvers

verify-battlefield: tests/verify_battlefield_scale
	./tests/verify_battlefield_scale

tests/verify_battlefield_scale: $(ENGINE_SRCS) $(ENGINE_HDRS) tests/verify_battlefield_scale.mm
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS_CORE) $(ENGINE_SRCS) tests/verify_battlefield_scale.mm -o tests/verify_battlefield_scale

verify-zero-cpu: build/libstarphysics.a tests/verify_zero_cpu.mm
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS_CORE) -framework Metal tests/verify_zero_cpu.mm build/libstarphysics.a -o tests/verify_zero_cpu
	./tests/verify_zero_cpu

verify-precision-broadphase: build/libstarphysics.a tests/verify_precision_broadphase.mm
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS_CORE) -framework Metal tests/verify_precision_broadphase.mm build/libstarphysics.a -o tests/verify_precision_broadphase
	./tests/verify_precision_broadphase

verify-real-world-cores: build/libstarphysics.a tests/verify_real_world_cores.mm
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS_CORE) -framework Metal tests/verify_real_world_cores.mm build/libstarphysics.a -o tests/verify_real_world_cores
	./tests/verify_real_world_cores

verify-wet-hair-audio: build/libstarphysics.a tests/verify_wet_hair_audio.mm
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS_CORE) -framework Metal tests/verify_wet_hair_audio.mm build/libstarphysics.a -o tests/verify_wet_hair_audio
	./tests/verify_wet_hair_audio

verify-moonshots: build/libstarphysics.a tests/verify_moonshots.mm
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS_CORE) -framework Metal tests/verify_moonshots.mm build/libstarphysics.a -o tests/verify_moonshots
	./tests/verify_moonshots

verify-code-tester: build/libstarphysics.a tests/verify_code_tester.mm
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS_CORE) -framework Metal tests/verify_code_tester.mm build/libstarphysics.a -o tests/verify_code_tester
	./tests/verify_code_tester

verify-foliage: build/libstarphysics.a tests/verify_foliage_pond_coupling.mm
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS_CORE) -framework Metal tests/verify_foliage_pond_coupling.mm build/libstarphysics.a -o tests/verify_foliage_pond_coupling
	./tests/verify_foliage_pond_coupling

verify-character-combat: build/libstarphysics.a tests/verify_character_combat.c
	$(CC) -Os -flto=thin -std=c11 -mmacosx-version-min=27.0 -Wall -Wextra -Wpedantic -Werror $(LDFLAGS) tests/verify_character_combat.c build/libstarphysics.a -lc++ -lobjc $(FRAMEWORKS_CORE) -o tests/verify_character_combat
	./tests/verify_character_combat

verify-weather-ecosystem: build/libstarphysics.a tests/verify_weather_ecosystem.c
	$(CC) -Os -flto=thin -std=c11 -mmacosx-version-min=27.0 -Wall -Wextra -Wpedantic -Werror $(LDFLAGS) tests/verify_weather_ecosystem.c build/libstarphysics.a -lc++ -lobjc $(FRAMEWORKS_CORE) -o tests/verify_weather_ecosystem
	./tests/verify_weather_ecosystem

verify-coreml-ane: build/libstarphysics.a tests/verify_coreml_ane.mm
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS_CORE) -framework CoreML -framework CoreVideo -framework Metal tests/verify_coreml_ane.mm build/libstarphysics.a -o tests/verify_coreml_ane
	./tests/verify_coreml_ane

app: ANEPhysics.app/Contents/MacOS/ANEPhysics

ANEPhysics.app/Contents/MacOS/ANEPhysics: $(ENGINE_SRCS) $(ENGINE_HDRS) app/ANEPhysicsApp.mm app/ANEPhysicsShaders.h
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

sync-starmap:
	python3 docs/sync_starmap.py

check-maps:
	python3 docs/sync_starmap.py --check

clean:
	rm -rf build tests/verify_ane_only tests/verify_full_suite tests/verify_gameplay_ane tests/verify_obb_3d tests/verify_trimesh_capsule tests/verify_massive_particles tests/verify_star_sdk_solvers tests/verify_battlefield_scale tests/verify_zero_cpu tests/verify_precision_broadphase tests/verify_real_world_cores tests/verify_wet_hair_audio tests/verify_moonshots tests/verify_code_tester tests/verify_foliage_pond_coupling tests/verify_character_combat tests/verify_weather_ecosystem tests/verify_c_sdk tests/verify_coreml_ane tests/bench_gpu_offload ANEPhysics.app

.PHONY: all lib lib-ios verify verify-sdk verify-zero-cpu verify-precision-broadphase verify-real-world-cores verify-wet-hair-audio verify-moonshots verify-code-tester verify-foliage verify-character-combat verify-weather-ecosystem verify-coreml-ane verify-particles verify-flagship verify-battlefield bench-offload verify-full verify-gameplay verify-obb verify-trimesh app install sync-starmap check-maps clean
