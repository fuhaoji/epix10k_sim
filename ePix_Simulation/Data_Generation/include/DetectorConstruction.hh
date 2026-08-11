#ifndef DETECTOR_CONSTRUCTION_HH
#define DETECTOR_CONSTRUCTION_HH

#include "G4VUserDetectorConstruction.hh"
#include "globals.hh"

class G4GenericMessenger;

// ---------------------------------------------------------------------------
// NOTE: check kNPixelsX / kNPixelsY / kPixelPitchX / kPixelPitchY against your
// current header before overwriting -- these are the values implied by the
// comments in DetectorConstruction.cc (352 x 384 pixels at 100 um pitch).
//
// The sensor thickness is now a runtime parameter:
//
//     /det/thicknessUm 500.3      # must come BEFORE /run/initialize
//
// GetThicknessUm() is static so that RunAction (which records it) and
// PrimaryGeneratorAction (which must launch from outside the slab) can read
// it without downcasting a G4VUserDetectorConstruction pointer -- geometry is
// shared across worker threads, so a single value is correct in MT mode too.
// ---------------------------------------------------------------------------
class DetectorConstruction : public G4VUserDetectorConstruction {
  public:
    DetectorConstruction();
    ~DetectorConstruction() override;

    G4VPhysicalVolume* Construct() override;

    static constexpr G4int    kNPixelsX    = 352;
    static constexpr G4int    kNPixelsY    = 384;
    static constexpr G4double kPixelPitchX = 100.0;   // um
    static constexpr G4double kPixelPitchY = 100.0;   // um

    // Nominal ePix10k sensor: 500 um thick (half = 250 um). Used only as the
    // fallback when no /det/thicknessUm is given -- every production macro
    // sets it explicitly.
    static constexpr G4double kDefaultThicknessUm = 500.0;
    static constexpr G4double kPixelHalfZ         = 0.5 * kDefaultThicknessUm;

    // Vacuum gap between the primary vertex and the sensor front face.
    static constexpr G4double kGunStandoffUm = 25.0;

    void SetThicknessUm(G4double tUm);
    static G4double GetThicknessUm();

  private:
    G4GenericMessenger* fMessenger = nullptr;
};

#endif  // DETECTOR_CONSTRUCTION_HH
