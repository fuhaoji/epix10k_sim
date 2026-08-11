#ifndef H5_SHOT_WRITER_HH
#define H5_SHOT_WRITER_HH

#include "hdf5.h"

#include <cstdint>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// ShotFileWriter
//
// Appends fixed-schema "shot" rows to a SINGLE HDF5 file, so one PixelSim
// process can emit all shots for one config instead of one file per shot.
//
// File layout (N grows as rows are appended; unlimited first dimension):
//
//   /EdepMap               (N, ny, nx)  float32   keV
//   /EntryMap              (N, ny, nx)  uint16    primary electrons
//   /num_electrons         (N,)         int32
//   /beam_energy_MeV       (N,)         float32
//   /detector_thickness_um (N,)         float32
//
// Row i of every dataset refers to the same shot. Nothing else is stored
// per row -- no n_entries, label, seed, source, or total_edep_keV.
//
// Geometry that is constant for the whole file (nx, ny, pixel pitch) is
// written once as root-group attributes, not repeated per row. Delete the
// AttrLong/AttrDouble calls in Open() if you want a truly bare file.
//
// Open() appends to an existing file rather than truncating it, which makes
// runs resumable after preemption. Each Append() is followed by an H5Fflush,
// so a killed job leaves a valid file containing every completed shot.
// ---------------------------------------------------------------------------
class ShotFileWriter {
  public:
    ShotFileWriter() = default;
    ~ShotFileWriter();

    ShotFileWriter(const ShotFileWriter&) = delete;
    ShotFileWriter& operator=(const ShotFileWriter&) = delete;

    // Create (or open-for-append) `path`. Returns false on any failure,
    // including an existing file whose nx/ny disagree with the arguments.
    bool Open(const std::string& path, int nx, int ny);

    bool IsOpen() const { return fFile >= 0; }
    long NumRows() const { return fNRows; }

    bool Append(const std::vector<float>& edepMap,
                const std::vector<uint16_t>& entryMap,
                long numElectrons,
                double beamEnergyMeV,
                double detThicknessUm);

    void Close();

  private:
    hid_t fFile    = -1;
    hid_t fDEdep   = -1;
    hid_t fDEntry  = -1;
    hid_t fDNElec  = -1;
    hid_t fDEnergy = -1;
    hid_t fDThick  = -1;

    int  fNx    = 0;
    int  fNy    = 0;
    long fNRows = 0;
};

#endif  // H5_SHOT_WRITER_HH
