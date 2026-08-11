#include "H5ShotWriter.hh"
#include "hdf5.h"
#include <iostream>

namespace {

constexpr unsigned kGzipLevel = 4;

void AttrLong(hid_t loc, const char* name, long long v) {
    hid_t s = H5Screate(H5S_SCALAR);
    hid_t a = H5Acreate2(loc, name, H5T_STD_I64LE, s, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(a, H5T_NATIVE_LLONG, &v);
    H5Aclose(a);
    H5Sclose(s);
}

void AttrDouble(hid_t loc, const char* name, double v) {
    hid_t s = H5Screate(H5S_SCALAR);
    hid_t a = H5Acreate2(loc, name, H5T_IEEE_F64LE, s, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(a, H5T_NATIVE_DOUBLE, &v);
    H5Aclose(a);
    H5Sclose(s);
}

void AttrString(hid_t loc, const char* name, const std::string& v) {
    hid_t t = H5Tcopy(H5T_C_S1);
    H5Tset_size(t, v.size() + 1);
    H5Tset_strpad(t, H5T_STR_NULLTERM);
    hid_t s = H5Screate(H5S_SCALAR);
    hid_t a = H5Acreate2(loc, name, t, s, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(a, t, v.c_str());
    H5Aclose(a);
    H5Sclose(s);
    H5Tclose(t);
}

// Compressed 2D dataset, one chunk = whole image (they are small).
hid_t Write2D(hid_t file, const char* name, hid_t fileType, hid_t memType,
              const void* data, hsize_t ny, hsize_t nx) {
    hsize_t dims[2] = {ny, nx};
    hid_t space = H5Screate_simple(2, dims, nullptr);
    hid_t dcpl  = H5Pcreate(H5P_DATASET_CREATE);
    H5Pset_chunk(dcpl, 2, dims);
    H5Pset_shuffle(dcpl);
    H5Pset_deflate(dcpl, kGzipLevel);

    hid_t dset = H5Dcreate2(file, name, fileType, space, H5P_DEFAULT, dcpl, H5P_DEFAULT);
    if (dset >= 0) H5Dwrite(dset, memType, H5S_ALL, H5S_ALL, H5P_DEFAULT, data);

    H5Pclose(dcpl);
    H5Sclose(space);
    return dset;  // caller closes
}

void Write1DFloat(hid_t loc, const char* name, const std::vector<float>& v,
                  const char* units) {
    if (v.empty()) return;
    hsize_t dims[1]  = {v.size()};
    hsize_t chunk[1] = {std::min<hsize_t>(v.size(), 8192)};

    hid_t space = H5Screate_simple(1, dims, nullptr);
    hid_t dcpl  = H5Pcreate(H5P_DATASET_CREATE);
    H5Pset_chunk(dcpl, 1, chunk);
    H5Pset_shuffle(dcpl);
    H5Pset_deflate(dcpl, kGzipLevel);

    hid_t dset = H5Dcreate2(loc, name, H5T_IEEE_F32LE, space, H5P_DEFAULT, dcpl, H5P_DEFAULT);
    if (dset >= 0) {
        H5Dwrite(dset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data());
        if (units) AttrString(dset, "units", units);
        H5Dclose(dset);
    }
    H5Pclose(dcpl);
    H5Sclose(space);
}

}  // namespace

bool WriteShotH5(const std::string& pathIn, const ShotData& d, bool writeEvents) {
    std::string path = pathIn;
    if (path.size() < 3 || path.compare(path.size() - 3, 3, ".h5") != 0) path += ".h5";

    const hsize_t nx = static_cast<hsize_t>(d.nx);
    const hsize_t ny = static_cast<hsize_t>(d.ny);
    if (d.edepMap.size() != nx * ny || d.entryMap.size() != nx * ny) {
        std::cerr << "[H5ShotWriter] map size mismatch, not writing " << path << std::endl;
        return false;
    }

    hid_t file = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (file < 0) {
        std::cerr << "[H5ShotWriter] could not create " << path << std::endl;
        return false;
    }

    hid_t dEdep = Write2D(file, "EdepMap", H5T_IEEE_F32LE, H5T_NATIVE_FLOAT,
                          d.edepMap.data(), ny, nx);
    if (dEdep >= 0) {
        AttrString(dEdep, "units", "keV");
        AttrString(dEdep, "axes", "y,x");
        AttrString(dEdep, "role", "input");
        H5Dclose(dEdep);
    }

    hid_t dEntry = Write2D(file, "EntryMap", H5T_STD_U16LE, H5T_NATIVE_UINT16,
                           d.entryMap.data(), ny, nx);
    if (dEntry >= 0) {
        AttrString(dEntry, "units", "primary electrons");
        AttrString(dEntry, "axes", "y,x");
        AttrString(dEntry, "role", "target");
        H5Dclose(dEntry);
    }

    // Run-level metadata on the root group
    hid_t root = H5Gopen2(file, "/", H5P_DEFAULT);
    AttrLong(root,   "n_primaries",      d.nPrimaries);
    AttrLong(root,   "n_entries",        d.nEntries);
    AttrLong(root,   "seed",             d.seed);
    AttrLong(root,   "nx",               d.nx);
    AttrLong(root,   "ny",               d.ny);
    AttrDouble(root, "pixel_pitch_x_um", d.pitchXum);
    AttrDouble(root, "pixel_pitch_y_um", d.pitchYum);
    AttrDouble(root, "total_edep_keV",   d.totalEdepKeV);
    AttrDouble(root, "beam_energy_MeV",  d.beamEnergyMeV);
    AttrString(root, "label",            d.label);
    AttrString(root, "format_version",   "1");
    H5Gclose(root);

    if (writeEvents && !d.x0.empty()) {
        hid_t grp = H5Gcreate2(file, "events", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (grp >= 0) {
            Write1DFloat(grp, "x0",           d.x0,       "mm");
            Write1DFloat(grp, "y0",           d.y0,       "mm");
            Write1DFloat(grp, "edep_total",   d.edepTot,  "keV");
            Write1DFloat(grp, "edep_primary", d.edepPrim, "keV");
            H5Gclose(grp);
        }
    }

    H5Fclose(file);
    return true;
}