#ifndef RunAction_hh
#define RunAction_hh

#include "G4UserRunAction.hh"
#include "G4GenericMessenger.hh"
#include "globals.hh"

#include <memory>
#include <vector>

class G4Run;

// RunAction now owns the 2D EdepMap / EntryMap arrays directly (no
// G4AnalysisManager, no ROOT). Each run (= one /run/beamOn call, i.e. one
// "shot") accumulates into these arrays and writes them straight to a
// per-job HDF5 file at EndOfRunAction. Multiple parallel jobs each get
// their own file (set via /analysis/setFileName in the macro, same as
// before) so there is no concurrent-write contention; a separate merge
// script combines all per-job files into one dataset afterward.
class RunAction : public G4UserRunAction {
public:
    RunAction();
    ~RunAction() override;

    void BeginOfRunAction(const G4Run*) override;
    void EndOfRunAction(const G4Run*) override;

    // Called by EventAction (which forwards from SteppingAction) to fill
    // the 2D maps. Positions are in Geant4 internal length units (mm).
    void FillEdepMap(G4double x_mm, G4double y_mm, G4double edepKeV);
    void FillEntryMap(G4double x_mm, G4double y_mm);

    // Called once per finished event to keep simple per-run QC stats.
    void AccumulateRunStats(G4double totalEdepKeV);

    // Bound to the /analysis/setFileName macro command so existing
    // macros keep working unchanged.
    void SetFileName(const G4String& name) { fFileName = name; }

private:
    static constexpr G4int kNX = 352;
    static constexpr G4int kNY = 384;
    static constexpr G4double kHalfX = 17.6;                    // mm
    static constexpr G4double kHalfY = 19.2;                    // mm
    static constexpr G4double kPitchX = 2.0 * kHalfX / kNX;     // mm
    static constexpr G4double kPitchY = 2.0 * kHalfY / kNY;     // mm

    std::vector<float> fEdepMap;    // flattened [kNX * kNY], row-major (x-major)
    std::vector<float> fEntryMap;   // flattened [kNX * kNY], row-major (x-major)

    G4double fRunTotalEdepKeV = 0.;
    G4int    fRunEventCount   = 0;

    G4String fFileName;
    std::unique_ptr<G4GenericMessenger> fMessenger;

    G4int BinX(G4double x_mm) const;
    G4int BinY(G4double y_mm) const;
    void  WriteHDF5() const;
};

#endif
