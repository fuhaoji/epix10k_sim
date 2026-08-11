#ifndef RunAction_hh
#define RunAction_hh

#include "G4UserRunAction.hh"
#include "globals.hh"

#include <cstdint>
#include <vector>

class G4Run;

// One run (/run/beamOn N) == one "shot" == one (EdepMap, EntryMap) training pair.
// Maps are accumulated in plain arrays and written straight to HDF5 at end of run.
// No G4AnalysisManager, no ROOT.
class RunAction : public G4UserRunAction {
public:
    RunAction();
    ~RunAction() override;

    void BeginOfRunAction(const G4Run*) override;
    void EndOfRunAction(const G4Run*) override;

    // From SteppingAction (via EventAction): deposit at a point in the sensor.
    void AddEdep(G4double x, G4double y, G4double edepKeV);

    // From EventAction at end of event: one primary that produced signal.
    void AddEntry(G4double x, G4double y, G4double totalEdepKeV, G4double primaryEdepKeV);

private:
    G4int PixelIndex(G4double x, G4double y) const;  // -1 if outside the sensor
    void  ClearLocal();

    std::vector<float>    fEdepMap;
    std::vector<uint16_t> fEntryMap;
    std::vector<float>    fX0, fY0, fEdepTot, fEdepPrim;
    G4double              fTotalEdepKeV = 0.;
};

#endif
