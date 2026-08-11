#ifndef H5SHOTWRITER_HH
#define H5SHOTWRITER_HH

#include <cstdint>
#include <string>
#include <vector>

// Everything needed to describe one "shot" (= one /run/beamOn N).
// Maps are stored row-major with shape (ny, nx), i.e. index = iy*nx + ix,
// so numpy/matplotlib see them as normal images with y vertical.
struct ShotData {
    int    nx = 0;                 // pixels along X (352)
    int    ny = 0;                 // pixels along Y (384)
    double pitchXum = 0.;          // um
    double pitchYum = 0.;          // um

    long   nPrimaries   = 0;       // electrons requested (beamOn N)
    long   nEntries     = 0;       // primaries that deposited > 0 energy
    double totalEdepKeV = 0.;
    long   seed         = 0;
    double beamEnergyMeV = 0.;
    std::string label;             // free-form tag, e.g. "8000"

    std::vector<float>    edepMap;   // keV per pixel   -> ML input
    std::vector<uint16_t> entryMap;  // counts per pixel -> ML target

    // Optional per-event ground truth (one entry per event with edep > 0)
    std::vector<float> x0, y0;              // mm, continuous entry position
    std::vector<float> edepTot, edepPrim;   // keV
};

// Returns true on success. Adds ".h5" to path if not already present.
bool WriteShotH5(const std::string& path, const ShotData& d,
                 bool writeEvents);  // <-- add shotIndex
#endif  // H5SHOTWRITER_HH
