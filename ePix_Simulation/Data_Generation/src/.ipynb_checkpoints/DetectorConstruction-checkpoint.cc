#include "DetectorConstruction.hh"

#include "G4RunManager.hh"
#include "G4NistManager.hh"
#include "G4Box.hh"
#include "G4LogicalVolume.hh"
#include "G4PVPlacement.hh"
#include "G4SystemOfUnits.hh"
#include "G4UserLimits.hh"
#include "G4Region.hh"
#include "G4RegionStore.hh"
#include "G4ProductionCuts.hh"
#include "G4GenericMessenger.hh"
#include "G4Threading.hh"

#include <atomic>
#include <iostream>

namespace {
// Shared by the master and every worker thread: geometry is common.
std::atomic<double> sThicknessUm{DetectorConstruction::kDefaultThicknessUm};
}  // namespace

DetectorConstruction::DetectorConstruction() : G4VUserDetectorConstruction() {
    // The detector construction is instantiated in main() before
    // /run/initialize, so /det/thicknessUm is available at macro time.
    if (!G4Threading::IsWorkerThread()) {
        fMessenger = new G4GenericMessenger(this, "/det/", "Sensor geometry");
        fMessenger->DeclareMethod("thicknessUm",
                                  &DetectorConstruction::SetThicknessUm,
                                  "Sensor thickness in micrometres "
                                  "(set before /run/initialize)");
    }
}

DetectorConstruction::~DetectorConstruction() { delete fMessenger; }

void DetectorConstruction::SetThicknessUm(G4double tUm) {
    if (tUm <= 0.) {
        std::cerr << "[DetectorConstruction] ignoring non-positive thickness "
                  << tUm << " um" << std::endl;
        return;
    }
    sThicknessUm.store(tUm);

    // Harmless before /run/initialize; required if set afterwards.
    if (auto* rm = G4RunManager::GetRunManager()) rm->GeometryHasBeenModified();
}

G4double DetectorConstruction::GetThicknessUm() { return sThicknessUm.load(); }

G4VPhysicalVolume* DetectorConstruction::Construct() {
    G4NistManager* nist = G4NistManager::Instance();

    // --- Materials ---
    G4Material* world_mat = nist->FindOrBuildMaterial("G4_Galactic");
    G4Material* pixel_mat = nist->FindOrBuildMaterial("G4_Si");

    // --- World Volume ---
    G4double world_size = 25.0 * cm;
    auto solidWorld = new G4Box("World", world_size, world_size, world_size);
    auto logicWorld = new G4LogicalVolume(solidWorld, world_mat, "World");
    auto physWorld  = new G4PVPlacement(
        0, G4ThreeVector(), logicWorld, "World", nullptr, false, 0, true);

    // --- Pixel Sensor Module (monolithic Si slab) ---
    // 352 pixels x 100 um = 35.2 mm in X
    // 384 pixels x 100 um = 38.4 mm in Y
    // Thickness is set at runtime via /det/thicknessUm; nominal 500 um.
    // (The old comment here said 450 um / half = 225 um, which contradicted
    //  kPixelHalfZ = 250 um in the header. Fixed.)
    G4double sensorHalfX = 0.5 * kNPixelsX * kPixelPitchX * um;
    G4double sensorHalfY = 0.5 * kNPixelsY * kPixelPitchY * um;
    G4double sensorHalfZ = 0.5 * GetThicknessUm() * um;

    G4cout << "[DetectorConstruction] sensor thickness = "
           << GetThicknessUm() << " um (half-Z = "
           << sensorHalfZ / um << " um)" << G4endl;

    auto solidSensor = new G4Box("Sensor", sensorHalfX, sensorHalfY, sensorHalfZ);
    auto logicSensor = new G4LogicalVolume(solidSensor, pixel_mat, "Sensor");

    // Step limiter: ensure multiple steps per pixel for accurate deposition
    G4double maxStep = 10.0 * um;
    logicSensor->SetUserLimits(new G4UserLimits(maxStep));

    // Region with production cuts. Reuse an existing region if Construct() is
    // called a second time (i.e. thickness changed after /run/initialize),
    // otherwise Geant4 aborts on the duplicate region name.
    auto* sensorRegion =
        G4RegionStore::GetInstance()->GetRegion("SensorRegion", false);
    if (!sensorRegion) sensorRegion = new G4Region("SensorRegion");
    sensorRegion->AddRootLogicalVolume(logicSensor);
    auto cuts = new G4ProductionCuts();
    cuts->SetProductionCut(1.0 * um);  // low-energy secondaries
    sensorRegion->SetProductionCuts(cuts);

    new G4PVPlacement(
        0, G4ThreeVector(0, 0, 0),
        logicSensor, "Sensor", logicWorld, false, 0, true);

    return physWorld;
}
