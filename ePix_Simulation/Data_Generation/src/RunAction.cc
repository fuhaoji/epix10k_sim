#include "RunAction.hh"
#include "DetectorConstruction.hh"
#include "H5ShotWriter.hh"

#include "G4AutoLock.hh"
#include "G4Exception.hh"
#include "G4GenericMessenger.hh"
#include "G4Run.hh"
#include "G4SystemOfUnits.hh"
#include "G4Threading.hh"
#include "Randomize.hh"

#include <cmath>
#include <cstdlib>
#include <iostream>

namespace {

// ---- geometry, taken straight from DetectorConstruction ----------------
constexpr G4int kNX = DetectorConstruction::kNPixelsX;   // 352
constexpr G4int kNY = DetectorConstruction::kNPixelsY;   // 384

// ---- output configuration, driven by macro commands -------------------
struct SimConfig {
    G4String fileName      = "";     // full path, ".h5" appended if missing
    G4double beamEnergyMeV = 3.12;   // also drives the particle gun
};
SimConfig gCfg;
G4GenericMessenger* gH5Messenger  = nullptr;
G4GenericMessenger* gSimMessenger = nullptr;

// ---- cross-thread accumulation (harmless no-op in sequential mode) ----
G4Mutex gMergeMutex = G4MUTEX_INITIALIZER;
std::vector<float>    gEdepMap;
std::vector<uint16_t> gEntryMap;

// ---- the single output file for this process --------------------------
ShotFileWriter gWriter;

void ResetGlobal() {
    G4AutoLock lock(&gMergeMutex);
    gEdepMap.assign(kNX * kNY, 0.f);
    gEntryMap.assign(kNX * kNY, 0);
}

}  // namespace

G4double GetConfiguredBeamEnergyMeV() { return gCfg.beamEnergyMeV; }

RunAction::RunAction() : G4UserRunAction() {
    // Create the messengers once, on the master/sequential thread only,
    // otherwise MT worker threads would re-register the same commands.
    if (!G4Threading::IsWorkerThread()) {
        if (gH5Messenger == nullptr) {
            gH5Messenger = new G4GenericMessenger(&gCfg, "/h5/", "HDF5 output");
            gH5Messenger->DeclareProperty(
                "fileName", gCfg.fileName,
                "Output .h5 path for this config; one row per /run/beamOn");
        }
        if (gSimMessenger == nullptr) {
            gSimMessenger = new G4GenericMessenger(&gCfg, "/sim/", "Beam setup");
            gSimMessenger->DeclareProperty(
                "beamEnergyMeV", gCfg.beamEnergyMeV,
                "Primary electron kinetic energy in MeV");
        }
    }
    ClearLocal();
}

RunAction::~RunAction() {
    if (IsMaster()) gWriter.Close();
}

void RunAction::ClearLocal() {
    fEdepMap.assign(kNX * kNY, 0.f);
    fEntryMap.assign(kNX * kNY, 0);
}

G4int RunAction::PixelIndex(G4double x, G4double y) const {
    const G4double pitchX = DetectorConstruction::kPixelPitchX * um;
    const G4double pitchY = DetectorConstruction::kPixelPitchY * um;
    const G4double halfX  = 0.5 * kNX * pitchX;
    const G4double halfY  = 0.5 * kNY * pitchY;

    const G4int ix = static_cast<G4int>(std::floor((x + halfX) / pitchX));
    const G4int iy = static_cast<G4int>(std::floor((y + halfY) / pitchY));
    if (ix < 0 || ix >= kNX || iy < 0 || iy >= kNY) return -1;
    return iy * kNX + ix;   // row-major (ny, nx)
}

void RunAction::AddEdep(G4double x, G4double y, G4double edepKeV) {
    const G4int idx = PixelIndex(x, y);
    if (idx < 0) return;
    fEdepMap[idx] += static_cast<float>(edepKeV);
}

void RunAction::AddEntry(G4double x, G4double y,
                         G4double /*totalEdepKeV*/, G4double /*primaryEdepKeV*/) {
    const G4int idx = PixelIndex(x, y);
    if (idx >= 0 && fEntryMap[idx] < 65535) fEntryMap[idx] += 1;
}

void RunAction::BeginOfRunAction(const G4Run*) {
    if (IsMaster()) {
        ResetGlobal();

        // Open (or reopen for append) the config file on the first run.
        if (!gWriter.IsOpen()) {
            G4String out = gCfg.fileName;
            if (out.empty()) {
                const char* env = std::getenv("PIXELSIM_H5_OUT");
                out = env ? G4String(env) : G4String("shots");
            }
            if (!gWriter.Open(out, kNX, kNY)) {
                G4Exception("RunAction::BeginOfRunAction", "H5_OPEN_FAILED",
                            FatalException,
                            "could not open the HDF5 output file");
            }
        }
    }
    ClearLocal();
}

void RunAction::EndOfRunAction(const G4Run* run) {
    // Merge this thread's contribution into the shared arrays.
    {
        G4AutoLock lock(&gMergeMutex);
        for (size_t i = 0; i < fEdepMap.size(); ++i) {
            gEdepMap[i] += fEdepMap[i];
            const G4int sum = gEntryMap[i] + fEntryMap[i];
            gEntryMap[i] = static_cast<uint16_t>(sum > 65535 ? 65535 : sum);
        }
    }

    if (!IsMaster()) return;  // only the master (or the sequential run) writes

    const long numElectrons = run ? run->GetNumberOfEvent() : 0;
    const double thicknessUm = DetectorConstruction::GetThicknessUm();

    std::vector<float>    edep;
    std::vector<uint16_t> entry;
    {
        G4AutoLock lock(&gMergeMutex);
        edep  = gEdepMap;
        entry = gEntryMap;
    }

    if (gWriter.Append(edep, entry, numElectrons,
                       gCfg.beamEnergyMeV, thicknessUm)) {
        G4cout << "[RunAction] row " << (gWriter.NumRows() - 1)
               << "  n_electrons=" << numElectrons
               << "  thickness="   << thicknessUm << " um" << G4endl;
    }
}
