#include "RunAction.hh"
#include "DetectorConstruction.hh"
#include "H5ShotWriter.hh"

#include "G4AutoLock.hh"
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

// ---- output configuration, driven by /h5/... macro commands -----------
struct H5Config {
    G4String fileName    = "";     // full path, ".h5" appended if missing
    G4String label       = "";     // free tag, e.g. the electron count
    G4bool   storeEvents = false;   // per-event ground-truth positions
};
H5Config gCfg;
G4GenericMessenger* gMessenger = nullptr;

// ---- cross-thread accumulation (harmless no-op in sequential mode) ----
G4Mutex gMergeMutex = G4MUTEX_INITIALIZER;
std::vector<float>    gEdepMap;
std::vector<uint16_t> gEntryMap;
std::vector<float>    gX0, gY0, gEdepTot, gEdepPrim;
G4double              gTotalEdepKeV = 0.;

void ResetGlobal() {
    G4AutoLock lock(&gMergeMutex);
    gEdepMap.assign(kNX * kNY, 0.f);
    gEntryMap.assign(kNX * kNY, 0);
    gX0.clear(); gY0.clear(); gEdepTot.clear(); gEdepPrim.clear();
    gTotalEdepKeV = 0.;
}

}  // namespace

RunAction::RunAction() : G4UserRunAction() {
    // Create the messenger once, on the master/sequential thread only,
    // otherwise MT worker threads would re-register the same commands.
    if (!G4Threading::IsWorkerThread() && gMessenger == nullptr) {
        gMessenger = new G4GenericMessenger(&gCfg, "/h5/", "HDF5 shot output");
        gMessenger->DeclareProperty("fileName", gCfg.fileName,
                                    "Output .h5 path for this run");
        gMessenger->DeclareProperty("label", gCfg.label,
                                    "Free-form tag stored as an attribute");
        gMessenger->DeclareProperty("storeEvents", gCfg.storeEvents,
                                    "Also store per-event primary positions");
    }
    ClearLocal();
}

RunAction::~RunAction() {}

void RunAction::ClearLocal() {
    fEdepMap.assign(kNX * kNY, 0.f);
    fEntryMap.assign(kNX * kNY, 0);
    fX0.clear(); fY0.clear(); fEdepTot.clear(); fEdepPrim.clear();
    fTotalEdepKeV = 0.;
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
    fTotalEdepKeV += edepKeV;
}

void RunAction::AddEntry(G4double x, G4double y,
                         G4double totalEdepKeV, G4double primaryEdepKeV) {
    const G4int idx = PixelIndex(x, y);
    if (idx >= 0 && fEntryMap[idx] < 65535) fEntryMap[idx] += 1;

    if (gCfg.storeEvents) {
        fX0.push_back(static_cast<float>(x / mm));
        fY0.push_back(static_cast<float>(y / mm));
        fEdepTot.push_back(static_cast<float>(totalEdepKeV));
        fEdepPrim.push_back(static_cast<float>(primaryEdepKeV));
    }
}

void RunAction::BeginOfRunAction(const G4Run*) {
    if (IsMaster()) ResetGlobal();
    ClearLocal();
}

void RunAction::EndOfRunAction(const G4Run* run) {
    // Merge this thread's contribution into the shared arrays.
    {
        G4AutoLock lock(&gMergeMutex);
        for (size_t i = 0; i < fEdepMap.size(); ++i) {
            gEdepMap[i]  += fEdepMap[i];
            const G4int sum = gEntryMap[i] + fEntryMap[i];
            gEntryMap[i] = static_cast<uint16_t>(sum > 65535 ? 65535 : sum);
        }
        gX0.insert(gX0.end(), fX0.begin(), fX0.end());
        gY0.insert(gY0.end(), fY0.begin(), fY0.end());
        gEdepTot.insert(gEdepTot.end(), fEdepTot.begin(), fEdepTot.end());
        gEdepPrim.insert(gEdepPrim.end(), fEdepPrim.begin(), fEdepPrim.end());
        gTotalEdepKeV += fTotalEdepKeV;
    }

    if (!IsMaster()) return;  // only the master (or the sequential run) writes

    G4String out = gCfg.fileName;
    if (out.empty()) {
        const char* env = std::getenv("PIXELSIM_H5_OUT");
        out = env ? G4String(env) : G4String("shot");
    }

    ShotData d;
    d.nx            = kNX;
    d.ny            = kNY;
    d.pitchXum      = DetectorConstruction::kPixelPitchX;
    d.pitchYum      = DetectorConstruction::kPixelPitchY;
    d.nPrimaries    = run ? run->GetNumberOfEvent() : 0;
    d.seed          = static_cast<long>(CLHEP::HepRandom::getTheSeed());
    d.label         = gCfg.label;
    d.beamEnergyMeV = 3.12;

    {
        G4AutoLock lock(&gMergeMutex);
        d.edepMap      = gEdepMap;
        d.entryMap     = gEntryMap;
        d.x0           = gX0;
        d.y0           = gY0;
        d.edepTot      = gEdepTot;
        d.edepPrim     = gEdepPrim;
        d.totalEdepKeV = gTotalEdepKeV;
    }

    if (gCfg.storeEvents) {
        d.nEntries = static_cast<long>(d.x0.size());
    } else {
        long n = 0;
        for (auto v : d.entryMap) n += v;
        d.nEntries = n;   // pixel counts; loses primaries that landed off-sensor
    }

    if (WriteShotH5(out, d, gCfg.storeEvents)) {
        G4cout << "[RunAction] wrote " << out
               << "  primaries=" << d.nPrimaries
               << "  entries="   << d.nEntries
               << "  Edep="      << d.totalEdepKeV << " keV" << G4endl;
    }
}