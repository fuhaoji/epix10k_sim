#ifndef EVENTACTION_HH
#define EVENTACTION_HH

#include "G4UserEventAction.hh"
#include "globals.hh"

class RunAction;

class EventAction : public G4UserEventAction {
public:
    explicit EventAction(RunAction* runAction);
    ~EventAction() override;

    void BeginOfEventAction(const G4Event*) override;
    void EndOfEventAction(const G4Event*) override;

    void SetPrimaryPosition(G4double x, G4double y, G4double z);
    void SetPrimaryEnergy(G4double e);

    // From SteppingAction
    void AccumulateEdep(G4double edep, G4int parentID);
    void AddEdepHit(G4double x, G4double y, G4double edep);

private:
    RunAction* fRunAction;
    G4double   fTotalEdep, fPrimaryEdep;
    G4double   fPrimaryX, fPrimaryY, fPrimaryZ, fPrimaryE;
};

#endif  // EVENTACTION_HH
