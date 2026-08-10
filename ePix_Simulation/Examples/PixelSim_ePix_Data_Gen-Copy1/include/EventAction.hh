#ifndef EventAction_hh
#define EventAction_hh

#include "G4UserEventAction.hh"
#include "globals.hh"

class RunAction;
class G4Event;

class EventAction : public G4UserEventAction {
public:
    explicit EventAction(RunAction* runAction);
    ~EventAction() override;

    void BeginOfEventAction(const G4Event*) override;
    void EndOfEventAction(const G4Event*) override;

    void SetPrimaryPosition(G4double x, G4double y, G4double z);
    void SetPrimaryEnergy(G4double e);
    void AccumulateEdep(G4double edep, G4int parentID);

    // Forwarded to RunAction so SteppingAction can fill the map without
    // needing its own RunAction pointer.
    void FillEdepMap(G4double x, G4double y, G4double edepKeV);

private:
    RunAction* fRunAction;

    G4double fTotalEdep;
    G4double fPrimaryEdep;
    G4double fPrimaryX, fPrimaryY, fPrimaryZ;
    G4double fPrimaryE;
};

#endif
