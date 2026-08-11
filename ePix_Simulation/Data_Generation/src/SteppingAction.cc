#include "SteppingAction.hh"
#include "EventAction.hh"
#include "DetectorConstruction.hh"

#include "G4Step.hh"
#include "G4Track.hh"
#include "G4SystemOfUnits.hh"

SteppingAction::SteppingAction(EventAction* eventAction)
    : G4UserSteppingAction(), fEventAction(eventAction) {}

SteppingAction::~SteppingAction() {}

void SteppingAction::UserSteppingAction(const G4Step* step) {
    // Only record steps inside the sensor volume
    auto volume = step->GetPreStepPoint()->GetTouchableHandle()->GetVolume();
    if (!volume) return;
    if (volume->GetName() != "Sensor") return;

    // Get energy deposit
    G4double edep = step->GetTotalEnergyDeposit();
    if (edep <= 0.) return;

    // Compute midpoint position
    G4ThreeVector prePos  = step->GetPreStepPoint()->GetPosition();
    G4ThreeVector postPos = step->GetPostStepPoint()->GetPosition();
    G4ThreeVector midPos  = 0.5 * (prePos + postPos);

    // Straight into the in-memory EdepMap (converted to keV downstream)
    fEventAction->AddEdepHit(midPos.x(), midPos.y(), edep);

    // Accumulate event-level totals
    G4int parentID = step->GetTrack()->GetParentID();
    fEventAction->AccumulateEdep(edep, parentID);
}
