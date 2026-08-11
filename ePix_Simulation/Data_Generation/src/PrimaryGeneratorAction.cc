#include "PrimaryGeneratorAction.hh"
#include "EventAction.hh"
#include "DetectorConstruction.hh"
#include "RunAction.hh"        // GetConfiguredBeamEnergyMeV()

#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4ParticleDefinition.hh"
#include "G4SystemOfUnits.hh"
#include "Randomize.hh"

#include <cmath>

PrimaryGeneratorAction::PrimaryGeneratorAction(EventAction* eventAction)
    : G4VUserPrimaryGeneratorAction(),
      fParticleGun(nullptr),
      fEventAction(eventAction)
{
    fParticleGun = new G4ParticleGun(1);

    auto particleTable = G4ParticleTable::GetParticleTable();
    auto particle = particleTable->FindParticle("e-");
    fParticleGun->SetParticleDefinition(particle);
    fParticleGun->SetParticleEnergy(GetConfiguredBeamEnergyMeV() * MeV);
    fParticleGun->SetParticleMomentumDirection(G4ThreeVector(0., 0., 1.));
}

PrimaryGeneratorAction::~PrimaryGeneratorAction() {
    delete fParticleGun;
}

void PrimaryGeneratorAction::GeneratePrimaries(G4Event* anEvent) {
    G4double halfX = 0.5 * DetectorConstruction::kNPixelsX
                     * DetectorConstruction::kPixelPitchX * um;
    G4double halfY = 0.5 * DetectorConstruction::kNPixelsY
                     * DetectorConstruction::kPixelPitchY * um;

    // The old code hard-coded z = -250 um, which was 25 um upstream of the
    // 450 um slab. With a 497-503 um sensor the front face sits at
    // -248.5 to -251.5 um, so a fixed -250 um would start some primaries
    // INSIDE the silicon. Derive the standoff from the actual thickness.
    G4double zpos = -(0.5 * DetectorConstruction::GetThicknessUm()
                      + DetectorConstruction::kGunStandoffUm) * um;

    G4double xpos = CLHEP::RandFlat::shoot(-halfX, halfX);
    G4double ypos = CLHEP::RandFlat::shoot(-halfY, halfY);

    // Cheap, and keeps the gun in sync if /sim/beamEnergyMeV was issued after
    // /run/initialize (which is when this object was constructed).
    const G4double wantMeV = GetConfiguredBeamEnergyMeV();
    if (std::abs(fParticleGun->GetParticleEnergy() / MeV - wantMeV) > 1e-9)
        fParticleGun->SetParticleEnergy(wantMeV * MeV);

    fParticleGun->SetParticlePosition(G4ThreeVector(xpos, ypos, zpos));
    fParticleGun->GeneratePrimaryVertex(anEvent);

    fEventAction->SetPrimaryPosition(xpos, ypos, zpos);
    fEventAction->SetPrimaryEnergy(fParticleGun->GetParticleEnergy());
}
