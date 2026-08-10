cmake_minimum_required(VERSION 3.16)
project(PixelSim)

# 1. Find Geant4 package with UI and Visualization drivers
find_package(Geant4 REQUIRED ui_all vis_all)

# 1b. Find HDF5 (for direct EdepMap/EntryMap output)
find_package(HDF5 REQUIRED COMPONENTS C)

# 2. Setup Geant4 include directories and compiler flags
include(${Geant4_USE_FILE})

# 3. Tell CMake where to find your .hh files
include_directories(${PROJECT_SOURCE_DIR}/include ${HDF5_INCLUDE_DIRS})

# 4. Automatically locate all your .cc source files
file(GLOB sources ${PROJECT_SOURCE_DIR}/src/*.cc)

# 5. Create the executable using the main file and all source files
add_executable(PixelSim PixelSim.cc ${sources})

# 6. Link the Geant4 and HDF5 libraries to your executable
target_link_libraries(PixelSim ${Geant4_LIBRARIES} ${HDF5_LIBRARIES})

foreach(_script ${PIXEL_SCRIPTS})
  configure_file(
    ${PROJECT_SOURCE_DIR}/${_script}
    ${PROJECT_BINARY_DIR}/${_script}
    COPYONLY
  )
endforeach()