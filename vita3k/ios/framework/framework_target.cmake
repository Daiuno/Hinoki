# vita3K.framework: the Vita3K core as an embeddable iOS framework with an Objective-C API, for hosts
# that bring their own UI. Included from vita3k/CMakeLists.txt when VITA3K_IOS_FRAMEWORK is on, in
# place of ios/ios_target.cmake (the Hinoki app with its SwiftUI front end, RAM helpers and StikJIT).

set(VITA3K_FRAMEWORK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/ios/framework")
set(VITA3K_FRAMEWORK_PUBLIC_HEADERS
	"${VITA3K_FRAMEWORK_DIR}/include/vita3K/vita3K.h"
	"${VITA3K_FRAMEWORK_DIR}/include/vita3K/Vita3KCore.h"
)

add_library(vita3k SHARED
	ios/framework/Vita3KCore.mm
	ios/framework/framework_bridge.cpp
	ios/framework/framework_bridge.h
	ios/cheats.cpp
	ios/cheats.h
	interface.cpp
	performance.cpp
	${VITA3K_FRAMEWORK_PUBLIC_HEADERS}
)

target_include_directories(vita3k PRIVATE
	"${CMAKE_CURRENT_SOURCE_DIR}"
	"${VITA3K_FRAMEWORK_DIR}"
	"${VITA3K_FRAMEWORK_DIR}/include"
)
target_link_libraries(vita3k PRIVATE
	camera
	cpu
	net
	SDL3::SDL3
	pugixml::pugixml
	moltenvk_static
	codec
	crypto
	"-framework Foundation"
	"-framework UIKit"
	"-framework QuartzCore"
	"-framework Metal"
	"-framework IOSurface"
	"-framework GameController"
	"-framework AVFoundation"
	"-framework AudioToolbox"
	"-framework Security"
)
# tvOS has no motion hardware and no CoreMotion. CoreHaptics stays: the SDK has it for the remote.
if(NOT VITA3K_PLATFORM_TVOS)
	target_link_libraries(vita3k PRIVATE "-framework CoreMotion" "-framework CoreHaptics")
endif()

set_source_files_properties(ios/framework/Vita3KCore.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")

if(VITA3K_PLATFORM_TVOS)
	set(VITA3K_FRAMEWORK_INFO_PLIST "${VITA3K_FRAMEWORK_DIR}/Info-tvos.plist")
else()
	set(VITA3K_FRAMEWORK_INFO_PLIST "${VITA3K_FRAMEWORK_DIR}/Info.plist")
endif()

set_target_properties(vita3k PROPERTIES
	FRAMEWORK TRUE
	MACOSX_FRAMEWORK_INFO_PLIST "${VITA3K_FRAMEWORK_INFO_PLIST}"
	PUBLIC_HEADER "${VITA3K_FRAMEWORK_PUBLIC_HEADERS}"
	INSTALL_NAME_DIR "@rpath"
	BUILD_WITH_INSTALL_NAME_DIR TRUE
)

# Only the Objective-C API is public; everything else stays internal so dead stripping works
target_link_options(vita3k PRIVATE
	"LINKER:-exported_symbols_list,${VITA3K_FRAMEWORK_DIR}/vita3K.exp"
	"LINKER:-dead_strip"
)

# Runtime assets live in vita3K.framework/Vita3KResources (the static assets path; see Vita3KCore.mm).
# The directory must not be named "resources": codesign treats that as the bundle Resources dir.
set(VITA3K_FRAMEWORK_BUNDLE_DIR "$<TARGET_BUNDLE_DIR:vita3k>")
add_custom_command(TARGET vita3k POST_BUILD
	COMMAND ${CMAKE_COMMAND} -E rm -rf "${VITA3K_FRAMEWORK_BUNDLE_DIR}/Vita3KResources"
	COMMAND ${CMAKE_COMMAND} -E make_directory
		"${VITA3K_FRAMEWORK_BUNDLE_DIR}/Vita3KResources/shaders-builtin"
		"${VITA3K_FRAMEWORK_BUNDLE_DIR}/Vita3KResources/icons"
		"${VITA3K_FRAMEWORK_BUNDLE_DIR}/Modules"
	COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/shaders-builtin/vulkan"
		"${VITA3K_FRAMEWORK_BUNDLE_DIR}/Vita3KResources/shaders-builtin/vulkan"
	COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/shaders-builtin/overlay"
		"${VITA3K_FRAMEWORK_BUNDLE_DIR}/Vita3KResources/shaders-builtin/overlay"
	# The rest of vita3k/icons is the desktop Qt GUI (resources.qrc). The core overlay only opens these.
	COMMAND ${CMAKE_COMMAND} -E copy_if_different
		"${CMAKE_CURRENT_SOURCE_DIR}/icons/cross.png"
		"${CMAKE_CURRENT_SOURCE_DIR}/icons/info.png"
		"${CMAKE_CURRENT_SOURCE_DIR}/icons/doublearrow.png"
		"${CMAKE_CURRENT_SOURCE_DIR}/icons/platinum.png"
		"${CMAKE_CURRENT_SOURCE_DIR}/icons/gold.png"
		"${CMAKE_CURRENT_SOURCE_DIR}/icons/silver.png"
		"${CMAKE_CURRENT_SOURCE_DIR}/icons/bronze.png"
		"${VITA3K_FRAMEWORK_BUNDLE_DIR}/Vita3KResources/icons"
	COMMAND ${CMAKE_COMMAND} -E copy_if_different "${VITA3K_FRAMEWORK_DIR}/module.modulemap"
		"${VITA3K_FRAMEWORK_BUNDLE_DIR}/Modules/module.modulemap"
	VERBATIM
)
