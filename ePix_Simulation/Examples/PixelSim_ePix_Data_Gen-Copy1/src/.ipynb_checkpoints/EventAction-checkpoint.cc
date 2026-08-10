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

void EventAction::FillEdepMap(G4double x, G4double y, G4double edepKeV) {
    fRunAction->FillEdepMap(x, y, edepKeV);
}

void EventAction::EndOfEventAction(const G4Event*) {
    if (fTotalEdep <= 0.) return;  // nothing deposited

    // Ground-truth entry map: one count per primary electron event.
    fRunAction->FillEntryMap(fPrimaryX, fPrimaryY);

    // Lightweight per-run QC stats (replaces the old TotalEdep/PrimaryEdep
    // 1D histograms — add a similar call here if you want PrimaryEdep
    // tracked too).
    fRunAction->AccumulateRunStats(fTotalEdep / keV);
}
