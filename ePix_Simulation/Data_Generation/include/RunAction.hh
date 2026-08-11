#ifndef RUN_ACTION_HH
#define RUN_ACTION_HH

#include "G4UserRunAction.hh"
#include "globals.hh"

#include <cstdint>
#include <vector>

class G4Run;

// One PixelSim process = one config = one output .h5 file.
// Each /run/beamOn appends exactly one row to that file.
class RunAction : public G4UserRunAction {
  public:
    RunAction();
    ~RunAction() override;

    void BeginOfRunAction(const G4Run*) override;
    void EndOfRunAction(const G4Run*) override;

    void AddEdep(G4double x, G4double y, G4double edepKeV);

    // The last two arguments are retained for signature compatibility with
    // EventAction.cc but are no longer stored: per-event ground truth is not
    // part of the output schema.
    void AddEntry(G4double x, G4double y,
                  G4double totalEdepKeV, G4double primaryEdepKeV);

  private:
    void  ClearLocal();
    G4int PixelIndex(G4double x, G4double y) const;

    std::vector<float>    fEdepMap;
    std::vector<uint16_t> fEntryMap;
};

// Single source of truth for the beam energy, set by /sim/beamEnergyMeV.
// Read by PrimaryGeneratorAction (to configure the gun) and by RunAction
// (to record it per shot), so the two can never disagree.
G4double GetConfiguredBeamEnergyMeV();

#endif  // RUN_ACTION_HH
