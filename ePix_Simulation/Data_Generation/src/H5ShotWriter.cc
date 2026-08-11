#include "H5ShotWriter.hh"
#include "DetectorConstruction.hh"

#include <algorithm>
#include <iostream>
#include <sys/stat.h>

namespace {

constexpr unsigned kGzipLevel   = 4;
constexpr hsize_t  kScalarChunk = 512;   // rows per chunk for the 1D columns

bool FileExists(const std::string& p) {
    struct stat st;
    return ::stat(p.c_str(), &st) == 0 && st.st_size > 0;
}

void AttrLong(hid_t loc, const char* name, long long v) {
    hid_t s = H5Screate(H5S_SCALAR);
    hid_t a = H5Acreate2(loc, name, H5T_STD_I64LE, s, H5P_DEFAULT, H5P_DEFAULT);
    if (a >= 0) { H5Awrite(a, H5T_NATIVE_LLONG, &v); H5Aclose(a); }
    H5Sclose(s);
}

void AttrDouble(hid_t loc, const char* name, double v) {
    hid_t s = H5Screate(H5S_SCALAR);
    hid_t a = H5Acreate2(loc, name, H5T_IEEE_F64LE, s, H5P_DEFAULT, H5P_DEFAULT);
    if (a >= 0) { H5Awrite(a, H5T_NATIVE_DOUBLE, &v); H5Aclose(a); }
    H5Sclose(s);
}

void AttrString(hid_t loc, const char* name, const std::string& v) {
    hid_t t = H5Tcopy(H5T_C_S1);
    H5Tset_size(t, v.size() + 1);
    H5Tset_strpad(t, H5T_STR_NULLTERM);
    hid_t s = H5Screate(H5S_SCALAR);
    hid_t a = H5Acreate2(loc, name, t, s, H5P_DEFAULT, H5P_DEFAULT);
    if (a >= 0) { H5Awrite(a, t, v.c_str()); H5Aclose(a); }
    H5Sclose(s);
    H5Tclose(t);
}

// One image per chunk: matches how a training DataLoader reads a sample.
hid_t CreateStack3D(hid_t file, const char* name, hid_t fileType,
                    hsize_t ny, hsize_t nx) {
    hsize_t dims[3]    = {0, ny, nx};
    hsize_t maxDims[3] = {H5S_UNLIMITED, ny, nx};
    hsize_t chunk[3]   = {1, ny, nx};

    hid_t space = H5Screate_simple(3, dims, maxDims);
    hid_t dcpl  = H5Pcreate(H5P_DATASET_CREATE);
    H5Pset_chunk(dcpl, 3, chunk);
    H5Pset_shuffle(dcpl);
    H5Pset_deflate(dcpl, kGzipLevel);

    hid_t dset = H5Dcreate2(file, name, fileType, space,
                            H5P_DEFAULT, dcpl, H5P_DEFAULT);
    H5Pclose(dcpl);
    H5Sclose(space);
    return dset;
}

hid_t CreateColumn1D(hid_t file, const char* name, hid_t fileType) {
    hsize_t dims[1]    = {0};
    hsize_t maxDims[1] = {H5S_UNLIMITED};
    hsize_t chunk[1]   = {kScalarChunk};

    hid_t space = H5Screate_simple(1, dims, maxDims);
    hid_t dcpl  = H5Pcreate(H5P_DATASET_CREATE);
    H5Pset_chunk(dcpl, 1, chunk);

    hid_t dset = H5Dcreate2(file, name, fileType, space,
                            H5P_DEFAULT, dcpl, H5P_DEFAULT);
    H5Pclose(dcpl);
    H5Sclose(space);
    return dset;
}

// Extend by one row and write `data` into the new slot.
bool AppendRow3D(hid_t dset, hid_t memType, const void* data,
                 hsize_t row, hsize_t ny, hsize_t nx) {
    hsize_t newDims[3] = {row + 1, ny, nx};
    if (H5Dset_extent(dset, newDims) < 0) return false;

    hid_t fspace = H5Dget_space(dset);
    hsize_t start[3] = {row, 0, 0};
    hsize_t count[3] = {1, ny, nx};
    H5Sselect_hyperslab(fspace, H5S_SELECT_SET, start, nullptr, count, nullptr);

    hsize_t memDims[2] = {ny, nx};
    hid_t   mspace     = H5Screate_simple(2, memDims, nullptr);

    herr_t st = H5Dwrite(dset, memType, mspace, fspace, H5P_DEFAULT, data);

    H5Sclose(mspace);
    H5Sclose(fspace);
    return st >= 0;
}

bool AppendRow1D(hid_t dset, hid_t memType, const void* value, hsize_t row) {
    hsize_t newDims[1] = {row + 1};
    if (H5Dset_extent(dset, newDims) < 0) return false;

    hid_t fspace = H5Dget_space(dset);
    hsize_t start[1] = {row};
    hsize_t count[1] = {1};
    H5Sselect_hyperslab(fspace, H5S_SELECT_SET, start, nullptr, count, nullptr);

    hsize_t memDims[1] = {1};
    hid_t   mspace     = H5Screate_simple(1, memDims, nullptr);

    herr_t st = H5Dwrite(dset, memType, mspace, fspace, H5P_DEFAULT, value);

    H5Sclose(mspace);
    H5Sclose(fspace);
    return st >= 0;
}

}  // namespace

ShotFileWriter::~ShotFileWriter() { Close(); }

bool ShotFileWriter::Open(const std::string& pathIn, int nx, int ny) {
    if (IsOpen()) return true;

    std::string path = pathIn;
    if (path.size() < 3 || path.compare(path.size() - 3, 3, ".h5") != 0)
        path += ".h5";

    fNx = nx;
    fNy = ny;

    const hsize_t hny = static_cast<hsize_t>(ny);
    const hsize_t hnx = static_cast<hsize_t>(nx);

    if (FileExists(path)) {
        // --- resume: reopen and continue after the last completed row -------
        fFile = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
        if (fFile < 0) {
            std::cerr << "[H5ShotWriter] exists but cannot open r/w: " << path
                      << std::endl;
            return false;
        }
        fDEdep   = H5Dopen2(fFile, "EdepMap", H5P_DEFAULT);
        fDEntry  = H5Dopen2(fFile, "EntryMap", H5P_DEFAULT);
        fDNElec  = H5Dopen2(fFile, "num_electrons", H5P_DEFAULT);
        fDEnergy = H5Dopen2(fFile, "beam_energy_MeV", H5P_DEFAULT);
        fDThick  = H5Dopen2(fFile, "detector_thickness_um", H5P_DEFAULT);

        if (fDEdep < 0 || fDEntry < 0 || fDNElec < 0 || fDEnergy < 0 ||
            fDThick < 0) {
            std::cerr << "[H5ShotWriter] incompatible existing file: " << path
                      << std::endl;
            Close();
            return false;
        }

        hid_t   sp = H5Dget_space(fDEdep);
        hsize_t dims[3] = {0, 0, 0};
        H5Sget_simple_extent_dims(sp, dims, nullptr);
        H5Sclose(sp);

        if (dims[1] != hny || dims[2] != hnx) {
            std::cerr << "[H5ShotWriter] geometry mismatch in " << path
                      << ": file is " << dims[1] << "x" << dims[2]
                      << ", run is " << ny << "x" << nx << std::endl;
            Close();
            return false;
        }

        fNRows = static_cast<long>(dims[0]);
        std::cout << "[H5ShotWriter] appending to " << path << " (already "
                  << fNRows << " rows)" << std::endl;
        return true;
    }

    // --- fresh file --------------------------------------------------------
    fFile = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (fFile < 0) {
        std::cerr << "[H5ShotWriter] could not create " << path << std::endl;
        return false;
    }

    fDEdep  = CreateStack3D(fFile, "EdepMap",  H5T_IEEE_F32LE, hny, hnx);
    fDEntry = CreateStack3D(fFile, "EntryMap", H5T_STD_U16LE,  hny, hnx);
    fDNElec  = CreateColumn1D(fFile, "num_electrons",         H5T_STD_I32LE);
    fDEnergy = CreateColumn1D(fFile, "beam_energy_MeV",       H5T_IEEE_F32LE);
    fDThick  = CreateColumn1D(fFile, "detector_thickness_um", H5T_IEEE_F32LE);

    if (fDEdep < 0 || fDEntry < 0 || fDNElec < 0 || fDEnergy < 0 ||
        fDThick < 0) {
        std::cerr << "[H5ShotWriter] dataset creation failed in " << path
                  << std::endl;
        Close();
        return false;
    }

    AttrString(fDEdep,  "units", "keV");
    AttrString(fDEdep,  "axes",  "shot,y,x");
    AttrString(fDEdep,  "role",  "input");
    AttrString(fDEntry, "units", "primary electrons");
    AttrString(fDEntry, "axes",  "shot,y,x");
    AttrString(fDEntry, "role",  "target");
    AttrString(fDNElec,  "units", "primary electrons per shot");
    AttrString(fDEnergy, "units", "MeV");
    AttrString(fDThick,  "units", "um");

    fNRows = 0;
    return true;
}

bool ShotFileWriter::Append(const std::vector<float>& edepMap,
                            const std::vector<uint16_t>& entryMap,
                            long numElectrons,
                            double beamEnergyMeV,
                            double detThicknessUm) {
    if (!IsOpen()) return false;

    const size_t nPix = static_cast<size_t>(fNx) * static_cast<size_t>(fNy);
    if (edepMap.size() != nPix || entryMap.size() != nPix) {
        std::cerr << "[H5ShotWriter] map size mismatch, row not written"
                  << std::endl;
        return false;
    }

    const hsize_t row = static_cast<hsize_t>(fNRows);
    const hsize_t hny = static_cast<hsize_t>(fNy);
    const hsize_t hnx = static_cast<hsize_t>(fNx);

    bool ok = true;
    ok &= AppendRow3D(fDEdep,  H5T_NATIVE_FLOAT,  edepMap.data(),  row, hny, hnx);
    ok &= AppendRow3D(fDEntry, H5T_NATIVE_UINT16, entryMap.data(), row, hny, hnx);

    const int32_t nElec  = static_cast<int32_t>(numElectrons);
    const float   energy = static_cast<float>(beamEnergyMeV);
    const float   thick  = static_cast<float>(detThicknessUm);

    ok &= AppendRow1D(fDNElec,  H5T_NATIVE_INT32, &nElec,  row);
    ok &= AppendRow1D(fDEnergy, H5T_NATIVE_FLOAT, &energy, row);
    ok &= AppendRow1D(fDThick,  H5T_NATIVE_FLOAT, &thick,  row);

    if (!ok) {
        std::cerr << "[H5ShotWriter] write error on row " << fNRows << std::endl;
        return false;
    }

    ++fNRows;

    // Flush so a preempted job still leaves every completed shot readable.
    H5Fflush(fFile, H5F_SCOPE_LOCAL);
    return true;
}

void ShotFileWriter::Close() {
    if (fDEdep   >= 0) { H5Dclose(fDEdep);   fDEdep   = -1; }
    if (fDEntry  >= 0) { H5Dclose(fDEntry);  fDEntry  = -1; }
    if (fDNElec  >= 0) { H5Dclose(fDNElec);  fDNElec  = -1; }
    if (fDEnergy >= 0) { H5Dclose(fDEnergy); fDEnergy = -1; }
    if (fDThick  >= 0) { H5Dclose(fDThick);  fDThick  = -1; }
    if (fFile    >= 0) { H5Fclose(fFile);    fFile    = -1; }
}
