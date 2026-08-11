#include "EventAction.hh"
#include "RunAction.hh"

#include "G4Event.hh"
#include "G4SystemOfUnits.hh"

EventAction::EventAction(RunAction* runAction)
    : G4UserEventAction(),
      fRunAction(runAction),
      fTotalEdep(0.), fPrimaryEdep(0.),
      fPrimaryX(0.), fPrimaryY(0.), fPrimaryZ(0.), fPrimaryE(0.)
{}

EventAction::~EventAction() {}

void EventAction::BeginOfEventAction(const G4Event*) {
    fTotalEdep = 0.;
    fPrimaryEdep = 0.;
}

void EventAction::SetPrimaryPosition(G4double x, G4double y, G4double z) {
    fPrimaryX = x; fPrimaryY = y; fPrimaryZ = z;
}

void EventAction::SetPrimaryEnergy(G4double e) {
    fPrimaryE = e;
}

void EventAction::AccumulateEdep(G4double edep, G4int parentID) {
    fTotalEdep += edep;
    if (parentID == 0) fPrimaryEdep += edep;
}

void EventAction::AddEdepHit(G4double x, G4double y, G4double edep) {
    fRunAction->AddEdep(x, y, edep / keV);
}

void EventAction::EndOfEventAction(const G4Event*) {
    if (fTotalEdep <= 0.) return;  // no signal -> no ground-truth hit

    // One entry per primary that actually deposited energy.
    fRunAction->AddEntry(fPrimaryX, fPrimaryY,
                         fTotalEdep / keV, fPrimaryEdep / keV);
}
