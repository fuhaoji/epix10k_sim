#include "RunAction.hh"

#include "G4Run.hh"

#include <algorithm>
#include <cmath>

#include <hdf5.h>

RunAction::RunAction()
    : G4UserRunAction(), fFileName("sim_output")
{
    // Reproduces the old "/analysis/setFileName <name>" macro command so
    // existing run macros (sparse_sims.sh) don't need to change.
    fMessenger = std::make_unique<G4GenericMessenger>(
        this, "/analysis/", "Output file control");
    fMessenger->DeclareMethod(
        "setFileName", &RunAction::SetFileName,
        "Base name for the per-run HDF5 output file (writes <name>.h5)");
}

RunAction::~RunAction() = default;

G4int RunAction::BinX(G4double x_mm) const {
    G4int ix = static_cast<G4int>(std::floor((x_mm + kHalfX) / kPitchX));
    return std::clamp(ix, 0, kNX - 1);
}

G4int RunAction::BinY(G4double y_mm) const {
    G4int iy = static_cast<G4int>(std::floor((y_mm + kHalfY) / kPitchY));
    return std::clamp(iy, 0, kNY - 1);
}

void RunAction::BeginOfRunAction(const G4Run*) {
    fEdepMap.assign(static_cast<size_t>(kNX) * kNY, 0.0f);
    fEntryMap.assign(static_cast<size_t>(kNX) * kNY, 0.0f);
    fRunTotalEdepKeV = 0.;
    fRunEventCount = 0;
}

void RunAction::FillEdepMap(G4double x_mm, G4double y_mm, G4double edepKeV) {
    const G4int ix = BinX(x_mm);
    const G4int iy = BinY(y_mm);
    fEdepMap[static_cast<size_t>(ix) * kNY + iy] += static_cast<float>(edepKeV);
}

void RunAction::FillEntryMap(G4double x_mm, G4double y_mm) {
    const G4int ix = BinX(x_mm);
    const G4int iy = BinY(y_mm);
    fEntryMap[static_cast<size_t>(ix) * kNY + iy] += 1.0f;
}

void RunAction::AccumulateRunStats(G4double totalEdepKeV) {
    fRunTotalEdepKeV += totalEdepKeV;
    fRunEventCount += 1;
}

void RunAction::WriteHDF5() const {
    G4String outName = fFileName.empty() ? G4String("sim_output") : fFileName;
    outName += ".h5";

    const hid_t file = H5Fcreate(outName.c_str(), H5F_ACC_TRUNC,
                                  H5P_DEFAULT, H5P_DEFAULT);
    if (file < 0) {
        G4cerr << "RunAction::WriteHDF5 - failed to create '" << outName
               << "'" << G4endl;
        return;
    }

    const hsize_t dims[2] = { static_cast<hsize_t>(kNX), static_cast<hsize_t>(kNY) };

    auto writeMap = [&](const char* name, const std::vector<float>& data) {
        const hid_t space = H5Screate_simple(2, dims, nullptr);
        const hid_t dset  = H5Dcreate2(file, name, H5T_NATIVE_FLOAT, space,
                                        H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(dset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data());
        H5Dclose(dset);
        H5Sclose(space);
    };

    // EdepMap: noisy detector-response input (keV per pixel)
    writeMap("EdepMap", fEdepMap);
    // EntryMap: clean ground-truth primary-electron entry positions
    writeMap("EntryMap", fEntryMap);

    // A couple of lightweight scalar attributes for QC / bookkeeping.
    auto writeScalarAttr = [&](const char* name, hid_t type, const void* value) {
        const hid_t aspace = H5Screate(H5S_SCALAR);
        const hid_t attr = H5Acreate2(file, name, type, aspace,
                                       H5P_DEFAULT, H5P_DEFAULT);
        H5Awrite(attr, type, value);
        H5Aclose(attr);
        H5Sclose(aspace);
    };
    writeScalarAttr("n_events", H5T_NATIVE_INT, &fRunEventCount);
    writeScalarAttr("total_edep_keV", H5T_NATIVE_DOUBLE, &fRunTotalEdepKeV);

    H5Fclose(file);
}

void RunAction::EndOfRunAction(const G4Run*) {
    WriteHDF5();
}
