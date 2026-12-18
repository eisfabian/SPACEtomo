#!/usr/bin/env python
# ===================================================================
# ScriptName:   scope
# Purpose:      Interface for microscope functions (inspired by Jonathan Bouvette).
#               More information at http://github.com/eisfabian/SPACEtomo
# Author:       Fabian Eisenstein
# Created:      2024/08/13
# Revision:     v1.4
# Last Change:  2026/12/18: MM parameters from the current Low Dose presets if no MM imaging state is given (#11); grid on stage from ReportLoadedSlot (SerialEM 4.3) instead of asking, loadGrid checks loaded slot
#               2026/11/24: polygon montage fitted with configured overlap, explain failed setup, image shift in blocks (#10)
#               2026/11/14: fixed name of unnamed JEOL cartridges (float ID)
#               2026/11/08: parameter queries also run in DUMMY mode (simulated microscope)
#               2026/11/07: fixed Low Dose area being stored as number after changing imaging state
#               2026/11/06: aperture commands try integer id first and fall back to letter
#               2026/07/17: added mag_index property + per-area *_mag_index params (View/Rec/Focus/Search)
#               2026/07/10: added checkMapArea to match manual maps to View/Search by pixel size
#               2026/02/22: fixed loadGrid indexing for JEOL, added unloadGrid, fixed openValves
#               2026/02/22: made checkAutoloader work with both Thermo and JEOL
#               2026/02/22: changed aperture commands to also work with JEOL
#               2025/05/31: added search params
#               2025/02/19: added beam blanking
#               2024/09/04: fixed autoloader check, fixed delay during imaging state change
#               2024/09/02: moved MicroscopeDummy to dummy modules
#               2024/08/27: added generation of detailed MM montage, made MicroscopeDummy work
#               2024/08/23: added MicroscopeDummy
#               2024/08/16: added save option to record, added polygon montage
# ===================================================================

# Check SerialEM availability
try:
    import serialem as sem
    # Check if PySEMSocket is connected
    try:
        sem.Delay(0, "s")
        SERIALEM = True
    except sem.SEMmoduleError:
        SERIALEM = False
except ModuleNotFoundError:
    SERIALEM = False

import sys
import time
import json
from pathlib import Path
import numpy as np

import SPACEtomo.modules.utils_sem as usem
from SPACEtomo.modules.buf import Buffer
from SPACEtomo.modules.nav import Navigator
from SPACEtomo.modules import utils
from SPACEtomo.modules.utils import log, serialem_check

from SPACEtomo import config

class Microscope:

    def __init__(self) -> None:

        #self.imaging_params = imaging_params

        self.low_dose = bool(sem.ReportLowDose()[0])
        self.low_dose_area = None

        # Limits
        self.tilt_limit = sem.ReportProperty("MaximumTiltAngle")
        self.is_limit = sem.ReportProperty("ImageShiftLimit")
        #self.stage_limit = sem.ReportProperty("StageLimits")       # not accessible by script command
        self.stage_limit = 990

        #self.imaging_params.IS_limit = self.is_limit

        # Properties
        self.ta_offset = sem.ReportProperty("TiltAxisOffset")
        self.use_coma_vs_is = False

        # Set user settings
        sem.SetUserSetting("DriftProtection", 1)
        sem.SetUserSetting("ShiftToTiltAxis", 1)
        sem.SetUserSetting("ShowStateNumbers", 1, 1)

        # Check autoloader
        self.loaded_grid = None
        self.autoloader = {}
        self.autoloader_type = None  # 'jeol' or 'thermo'
        #self.checkAutoloader()

    ### Properties

    @property
    def stage(self):
        return np.array(sem.ReportStageXYZ())
    
    @property
    def tilt_angle(self):
        return sem.ReportTiltAngle()
    
    @property
    def image_shift(self):
        isx, isy, *_ = sem.ReportImageShift()
        return np.array((isx, isy))
    
    @property
    def specimen_shift(self):
        return np.array(sem.ReportSpecimenShift())
    
    @property
    def defocus(self):
        return float(sem.ReportDefocus())
    
    @property
    def spot_size(self):
        return int(sem.ReportSpotSize())
     
    @property
    def condenser_lens(self):
        return float(sem.ReportPercentC2()[0]) # Returns fractional lens strength as second value

    @property
    def is_jeol(self):
        if self.autoloader_type is None:
            self.checkAutoloader()
        return self.autoloader_type == 'jeol'

    @staticmethod
    def _apertureCommand(command, name, *args):
        """Calls aperture command with integer aperture id, falls back to letter if SerialEM rejects the integer."""
        try:
            return command({'C': 1, 'O': 2, 'S': 4}[name], *args)
        except TypeError:
            # Python module arg types can differ between SerialEM versions
            return command(name, *args)

    @property
    def condenser_aperture(self):
        try:
            sem.StartTry(1)
            return int(self._apertureCommand(sem.ReportApertureSize, 'C'))
        except sem.SEMerror:
            log(f"WARNING: Could not access C2 aperture. Please check if SerialEM has aperture control!")
            return 0
        finally:
            sem.EndTry()

    @property
    def objective_aperture(self):
        try:
            sem.StartTry(1)
            return int(self._apertureCommand(sem.ReportApertureSize, 'O'))
        except sem.SEMerror:
            log(f"WARNING: Could not access objective aperture. Please check if SerialEM has aperture control!")
            return 0
        finally:
            sem.EndTry()

    @property
    def beam_size(self):

        # Check if illuminated area is accessible
        if sem.ReportProperty("UseIlluminatedAreaForC2"):
            return sem.ReportIlluminatedArea() * 100
        else:
            # Calculate beam size from C2 aperture and config
            log(f"DEBUG: Could not access beam size. Calculating from config and C2 aperture...")
            beam_size = config.beam_sizes[self.micro_probe] * self.condenser_aperture / config.smallest_c2_aperture
            log(f"DEBUG: Calculated beam size: {beam_size}")
            return beam_size

    @property
    def beam_shift(self):
        return np.array(sem.ReportBeamShift())

    @property
    def beam_tilt(self):
        return np.array(sem.ReportBeamTilt())
    
    @property
    def micro_probe(self):
        return int(sem.ReportProbeMode())
    
    @property
    def magnification(self):
        return int(sem.ReportMag()[0]) # Returns low mag mode as second value, and TEM, EFTEM, STEM as third value

    @property
    def mag_index(self):
        """Mag index of the current Low Dose area. Requires SerialEM 4.3+ (GetLowDoseAreaParams); returns None otherwise."""
        if not self.low_dose_area:
            return None
        ld_params = usem.getLowDoseParams(self.low_dose_area)
        return ld_params["mag_index"] if ld_params is not None else None

    @property
    def camera(self):
        try:
            sem.StartTry(1)
            area = self.low_dose_area if self.low_dose_area else "R"
            read_mode = int(sem.ReportReadMode(area))
        except sem.SEMmoduleError:
            read_mode = None
        finally:
            sem.EndTry()

        return int(sem.CameraProperties()[5]), read_mode
    
    @property
    def camera_dims(self):
        camera_properties = sem.CameraProperties()
        return np.array([camera_properties[0], camera_properties[1]], dtype=int)
    
    @property
    def camera_pix_size(self):
        return sem.CameraProperties()[4]
    
    @property
    def exposure_time(self):
        area = self.low_dose_area if self.low_dose_area else "R"
        exposure_time, drift_settling = sem.ReportExposure(area)
        #binning = sem.ReportBinning(area)
        return exposure_time

    @property
    def energy_filter(self):
        if not self.has_energy_filter:
            return 0, 0, 0
        
        slit_width, energy_loss, slit_in = sem.ReportEnergyFilter()
        return int(slit_in), slit_width, energy_loss

    @property
    def has_energy_filter(self):
        try:
            sem.StartTry(1)
            sem.ReportEnergyFilter()
        except sem.SEMerror:
            return False
        finally:
            sem.EndTry()
        return True

    def getMatrices(self, mag_index=0, camera=None):
        matrices = {}
        matrices["s2ss"] = np.array(sem.StageToSpecimenMatrix(mag_index)).reshape((2, 2))
        matrices["ss2s"] = np.array(sem.SpecimenToStageMatrix(mag_index)).reshape((2, 2))
        matrices["is2ss"] = np.array(sem.ISToSpecimenMatrix(mag_index)).reshape((2, 2))
        matrices["ss2is"] = np.array(sem.SpecimenToISMatrix(mag_index)).reshape((2, 2))
        matrices["c2ss"] = np.array(sem.CameraToSpecimenMatrix(mag_index)).reshape((2, 2))
        matrices["ss2c"] = np.array(sem.SpecimenToCameraMatrix(mag_index)).reshape((2, 2))
        return matrices
        
    ### Setters

    def setImageShift(self, image_shift, relative=False):
        """Applies image shift."""

        if not relative:
            sem.SetImageShift(image_shift[0], image_shift[1], 0, int(self.use_coma_vs_is))
        else:
            sem.ImageShiftByUnits(image_shift[0], image_shift[1], 0, int(self.use_coma_vs_is))

    def setSpecimenShift(self, specimen_shift, relative=False):
        """Applies image shift in specimen coordinates."""

        if not relative:
            try:
                image_shift = self.getMatrices()["ss2is"] @ specimen_shift
            except (AttributeError, ValueError):
                log(f"ERROR: Could not convert specimen shift to image shift.")
                return
            sem.SetImageShift(image_shift[0], image_shift[1], 0, int(self.use_coma_vs_is))
        else:
            sem.ImageShiftByMicrons(specimen_shift[0], specimen_shift[1], 0, int(self.use_coma_vs_is))

    def setDefocus(self, defocus, relative=False):
        """Applies defocus."""

        if not relative:
            sem.SetDefocus(defocus)
        else:
            if defocus != 0:
                sem.ChangeFocus(defocus)

    def setSpotSize(self, spot_size: int):
        """Sets spot size."""

        sem.SetSpotSize(spot_size)

    def setCondenserLens(self, value):
        """Sets condenser lens/illuminated area."""

        sem.SetPercentC2(value)

    def setBeamShift(self, beam_shift, relative=False):
        """Applies beam shift."""

        if not relative:
            sem.SetBeamShift(*beam_shift)
        else:
            sem.MoveBeamByMicrons(*beam_shift)

    def setBeamTilt(self, tilt_xy=None, auto=False):
        """Sets beam tilt."""

        if tilt_xy and not auto:
            sem.SetBeamTilt(*tilt_xy)
        elif auto:
            try:
                sem.StartTry(1)
                sem.RestoreBeamTilt()
            except sem.SEMerror:
                log(f"DEBUG: No need to restore beam tilt.")
            finally:
                sem.EndTry()

            sem.AdjustBeamTiltforIS()
        else:
            log(f"ERROR: No beam tilt value given!")

    def setMicroProbe(self, probe_mode: int):
        """Turns micro-probe on (1) or off (0)."""

        if probe_mode != self.micro_probe:
            sem.SetProbeMode(str(probe_mode))

    def setMag(self, mag: int):
        """Switches mag by number or index."""

        # Switch to IM mag depending on if mag index or mag value was given
        if mag < 50:
            sem.SetMagIndex(mag)
        else:
            sem.SetMag(mag)

    def setCamera(self, camera_id: int, read_mode: int= None):
        """Selects camera."""

        sem.SelectCamera(camera_id)
        if read_mode is not None:
            area = self.low_dose_area if self.low_dose_area else "R"
            sem.SetK2ReadMode(area, read_mode)

    def setEnergyFilter(self, slit_in, slit_width, energy_loss=0):
        """Sets energy filter slit settings."""

        if not self.has_energy_filter:
            return

        sem.SetSlitIn(slit_in)
        sem.SetSlitWidth(slit_width)
        sem.SetEnergyLoss(energy_loss)

    def setExposureTime(self, time):
        """Sets exposure time."""

        area = self.low_dose_area if self.low_dose_area else "R"
        sem.SetExposure(area, time)

    def moveStage(self, xyz, relative=False):
        """Moves stage to x, y, z."""
        
        # Add z coord if missing
        if len(xyz) == 2:
            xyz = np.append(xyz, 0 if relative else self.stage[2])

        if relative:
            sem.MoveStage(*xyz)
        else:
            sem.MoveStageTo(*xyz)

    def tiltStage(self, tilt, backlash=True, threshold=0.1, force=False):
        """Tilts stage to target angle."""

        # Check if tilt changed
        if abs(tilt - self.tilt_angle) <= threshold and not force:
            log(f"DEBUG: Tilt angle change is <={threshold} degrees and tilt action will be skipped.")
            return

        # Check tilt limit
        if abs(tilt) > self.tilt_limit:
            log(f"ERROR: {tilt} goes beyond maximum stage tilt [{self.tilt_limit}]!")
            return False

        # Do backlash correction
        if backlash and tilt < self.tilt_angle:
            if abs(tilt - 2) > self.tilt_limit:
                log(f"WARNING: Backlash step was skipped to remain within tilt limits.")
            else:
                sem.TiltTo(tilt - 2)
        
        # Tilt to angle
        sem.TiltTo(tilt)

    ### Simple actions

    def record(self, save="", view=False):
        """Records an image and optionally saves it to file."""

        # Check if dewars are refilling
        if self.magnification > 10000 and not view:
            log(f"DEBUG: Checking dewars and pumps...")
            sem.ManageDewarsAndPumps(1)

        # Find file to save to
        if save:
            save = Path(save)
            # Check if file is open
            if sem.IsImageFileOpen(str(save)):
                log(f"DEBUG: File already open.")
                usem.switchToFile(save)
            else:
                # Open file or create new file
                if save.exists():
                    log(f"DEBUG: Reopening file.")
                    usem.openOldFile(str(save))
                    #sem.OpenOldFile(str(save))
                else:
                    log(f"DEBUG: Creating new file.")
                    sem.OpenNewFile(str(save))

        sem.SetBeamBlank(0)
        if not view:
            sem.R()
        else:
            sem.V()
        sem.SetBeamBlank(1)
        if save:
            sem.S()

        # Roll buffers
        Buffer.rollBuffers()#skip=["A"])

    def autofocus(self, target=0.0, measure=False):
        """Uses beam tilt routine to determine defocus and optionally adjusts it to target defocus."""

        sem.SetBeamBlank(0)
        if not measure:
            sem.SetTargetDefocus(target)
            sem.G(1, -1)
        else:
            sem.G(-1, -1)
        sem.SetBeamBlank(1)
        defocus, *_ = sem.ReportAutoFocus()
        drift = np.linalg.norm(sem.ReportFocusDrift())
        return defocus, drift

    def eucentricity(self, rough=True):
        """Call eucentricity routine."""

        sem.SetBeamBlank(0)
        if rough:
            sem.Eucentricity(1)         # Rough
        else:
            sem.Eucentricity(6)         # Refine and realign
        sem.SetBeamBlank(1)

    def findZLP(self, interval_min=0):
        """Runs zero loss peak routine."""
        sem.SetBeamBlank(0)
        sem.RefineZLP(interval_min, -1) # -1 for Preview instead of Trial
        sem.SetBeamBlank(1)

    def changeImagingState(self, target_state, low_dose_expected=None):
        """Changes SerialEM imaging state. An empty list keeps the current conditions (Low Dose presets) and only turns Low Dose on or off as expected."""

        # Deal with list of imaging states for different low dose areas
        if not isinstance(target_state, list):
            target_state = [target_state]

        if not target_state:
            low_dose = bool(sem.ReportLowDose()[0])
            if low_dose_expected and not low_dose:
                log("DEBUG: No imaging state given. Turning on Low Dose with its current presets...")
                sem.SetLowDoseMode(1)
            elif low_dose_expected is False and low_dose:
                self.exitLowDose()
        elif self.low_dose or self.low_dose_area is not None:               # Exit Low Dose and wait to avoid occasional DM crash when switching from LD to LM
            self.exitLowDose()

        for state in target_state:
            err = sem.GoToImagingState(str(state))
            if err > 0:
                if err == 1 or err == 3:
                    log(f"ERROR: Imaging state [{state}] not found!")
                elif err == 2:
                    log(f"ERROR: Imaging state [{state}] ambigous!")
                elif err >= 4:
                    log(f"ERROR: Imaging state [{state}] could not be set!")

        # Check if imaging state is a low dose state.
        low_dose, area = sem.ReportLowDose()
        self.low_dose = bool(low_dose)
        self.low_dose_area = "VFTRS"[int(area)] if self.low_dose and area >= 0 else None     # SerialEM reports the area as 0-4, -1 if undefined

        # Check if imaging state fits expectation
        if low_dose_expected is not None:
            if self.low_dose != low_dose_expected:
                log(f"WARNING: Imaging state does not fit expected low dose state!")
                return False
        return True

    def changeLowDoseArea(self, area):
        """Changes Low Dose area."""

        if self.low_dose:
            sem.GoToLowDoseArea(area)
            self.low_dose_area = area
            return sem.ReportLDDefocusOffset("V")
        else:
            log("ERROR: Imaging state is not in Low Dose!")

    def exitLowDose(self, delay=1):
        """Exits Low Dose mode."""

        sem.SetLowDoseMode(0)
        if self.has_energy_filter:
            sem.SetSlitIn(0)

        self.low_dose = False
        self.low_dose_area = None

        time.sleep(delay)

    def changeC2Aperture(self, size=0):
        """Inserts C2 aperture of given size or retracts aperture if size is 0."""

        # Cannot take out C2 aperture
        if not size:
            return
        
        try:
            sem.StartTry(1)
            self._apertureCommand(sem.SetApertureSize, 'C', size)
        except sem.SEMerror:
            log(f"WARNING: Could not insert C2 aperture. Please check if SerialEM has aperture control!")
        finally:
            sem.EndTry()

    def changeObjAperture(self, size=0):
        """Inserts objective aperture of given size or retracts aperture if size is 0."""

        try:
            sem.StartTry(1)
            self._apertureCommand(sem.SetApertureSize, 'O', size)
        except sem.SEMerror:
            log(f"WARNING: Could not insert objective aperture. Please check if SerialEM has aperture control!")
        finally:
            sem.EndTry()

    def openValves(self, open=True):
        if open:
            # Open column valves
            sem.SetColumnOrGunValve(1)
        else:
            # Close column valves
            sem.SetColumnOrGunValve(0)

    def checkAutoloader(self):
        """Checks autoloader slots for both Thermo/FEI and JEOL microscopes."""

        # Try Thermo/FEI approach first (faster, doesn't require inventory)
        is_jeol = False
        try:
            sem.StartTry(1)
            test_status = sem.ReportSlotStatus(1)
            # Thermo/FEI returns 1-2 values, JEOL returns 6 values or -1
            if isinstance(test_status, (list, tuple)) and len(test_status) >= 6:
                # This is JEOL format, need to run inventory
                is_jeol = True
            elif test_status == -1:
                # Could be JEOL without inventory, try running it
                is_jeol = True
        except sem.SEMerror:
            # If error, might be JEOL needing inventory
            is_jeol = True
        finally:
            sem.EndTry()

        if is_jeol:
            # Run JEOL inventory (this can be slow)
            log(f"DEBUG: Detected JEOL autoloader, running inventory check...")
            try:
                sem.StartTry(1)
                sem.LongOperation("In")
                self.autoloader_type = 'jeol'
            except sem.SEMerror:
                log(f"WARNING: Could not run autoloader inventory. Falling back to Thermo/FEI approach.")
                is_jeol = False
                self.autoloader_type = 'thermo'
            finally:
                sem.EndTry()
        else:
            log(f"DEBUG: Detected Thermo/FEI autoloader.")
            self.autoloader_type = 'thermo'

        if is_jeol:
            # JEOL autoloader: use array index approach (1-based)
            index = 1  # JEOL inventory array indices start at 1
            max_attempts = 20  # Safety limit for array iteration
            while index < max_attempts:
                try:
                    slot_status = sem.ReportSlotStatus(index)
                except sem.SEMerror:
                    slot_status = [-1]

                if not isinstance(slot_status, (list, tuple)):
                    slot_status = [slot_status]

                # JEOL returns -1 if index out of range
                if slot_status[0] == -1:
                    break
                
                # JEOL returns: cartridge_id, location, slot_num, cart_type, angle, name
                if isinstance(slot_status, (list, tuple)) and len(slot_status) >= 6:
                    cartridge_id, location, slot_num, cart_type, angle, grid_name = slot_status[:6]
                    # location: 0=unknown, 1=magazine, 2=storage, 3=stage
                    if grid_name and grid_name != "!NONAME!" and grid_name != "\\":
                        self.autoloader[index] = grid_name
                        log(f"DEBUG: JEOL inventory index {index}, cart_id {cartridge_id}: {grid_name} (location={location}, slot={slot_num})")
                    else:
                        # Generate default name if not provided
                        default_name = f"Grid{int(cartridge_id):03d}"      # SerialEM reports the ID as float
                        self.autoloader[index] = default_name
                        log(f"DEBUG: JEOL inventory index {index}, cart_id {cartridge_id}: {default_name} (no user name provided)")
                    if location == 3 and not self.loaded_grid:  # On stage (named or not)
                        log(f"DEBUG: Grid [{self.autoloader[index]}] in inventory index {index} is currently on the stage.")
                        self.loaded_grid = index
                
                index += 1
        else:
            # Thermo/FEI autoloader: use slot number approach
            loaded_slot = self.reportLoadedSlot()   # None: unknown, ask user for named empty slots
            if loaded_slot is None:
                log(f"DEBUG: SerialEM cannot report the slot of the grid on the stage (needs SerialEM 4.3 and the UTAPI loader service).")
            else:
                log(f"DEBUG: Slot of grid on the stage: {loaded_slot}")
            for slot in range(1, 13):
                slot_status = sem.ReportSlotStatus(slot)

                if not isinstance(slot_status, (list, tuple)):
                    slot_status = [slot_status]

                log(f"DEBUG: Slot {slot} status: {slot_status}")
                # Thermo/FEI: slot_status[0] is -1 (error), 0 (empty), or 1 (occupied)
                if loaded_slot and slot == loaded_slot:     # Reported on the stage by SerialEM (slot itself usually reports empty)
                    if len(slot_status) > 1 and isinstance(slot_status[-1], str) and slot_status[-1] != "!NONAME!" and slot_status[-1] != "\\":
                        self.autoloader[slot] = slot_status[-1]
                    else:
                        log(f"WARNING: Please enter names for occupied slots in the Autoloader panel!")
                        log(f"NOTE: Naming grid in slot {slot} to G{str(slot).zfill(2)} internally.")
                        self.autoloader[slot] = "G" + str(slot).zfill(2)
                    self.loaded_grid = slot
                    log(f"DEBUG: Grid [{self.autoloader[slot]}] from slot {slot} is currently on the stage.")
                elif slot_status[0] > 0:  # Occupied
                    if len(slot_status) > 1 and isinstance(slot_status[-1], str) and slot_status[-1] != "!NONAME!" and slot_status[-1] != "\\":
                        self.autoloader[slot] = slot_status[-1]
                    else:
                        log(f"WARNING: Please enter names for occupied slots in the Autoloader panel!")
                        log(f"NOTE: Naming grid in slot {slot} to G{str(slot).zfill(2)} internally.")
                        self.autoloader[slot] = "G" + str(slot).zfill(2)
                elif slot_status[0] == 0:  # Empty but has name info available
                    if len(slot_status) > 1 and isinstance(slot_status[-1], str) and slot_status[-1] != "!NONAME!" and slot_status[-1] != "\\":
                        log(f"DEBUG: Slot label: {slot_status[-1]}, Type: {type(slot_status[-1])}, Len: {len(slot_status[-1])}")
                        if loaded_slot is not None:
                            # SerialEM reported the loaded slot: this grid is not on the stage
                            log(f"WARNING: Slot {slot} [{slot_status[-1]}] is empty and its grid is not on the stage. Please only enter names for occupied slots in the Autoloader panel!")
                            continue
                        self.autoloader[slot] = slot_status[-1]
                        if not self.loaded_grid:
                            on_stage = sem.YesNoBox("\n".join(["GRID LOADED?", "", f"Is the grid from slot {slot} [{self.autoloader[slot]}] currently on the stage?"]))
                            if on_stage:
                                self.loaded_grid = slot
                            else:
                                log(f"WARNING: Please only enter names for occupied slots in the Autoloader panel!")

        # Deal with missing cassette and grid on stage
        if not len(self.autoloader):
            log(f"WARNING: Autoloader cassette is not present or empty!")
            if not self.loaded_grid:
                on_stage = sem.YesNoBox("\n".join(["GRID LOADED?", "", f"Is the desired grid currently on the stage?"]))
                if on_stage:
                    self.loaded_grid = "stage"
                    sem.EnterString("grid_name", "Please provide a grid name for the currently loaded grid!")
                    grid_name = sem.GetVariable("grid_name").strip()
                    self.autoloader[self.loaded_grid] = grid_name
                else:
                    log(f"ERROR: No grid in the microscope!")
                    sys.exit()

    def reportLoadedSlot(self):
        """Returns the autoloader slot of the grid on the stage (0: none) or None if SerialEM cannot report it."""

        # JEOL: the cassette inventory already lists the cartridge on the stage (ReportLoadedSlot reports a 0-based inventory index there)
        if self.autoloader_type == 'jeol':
            return None

        # Thermo/FEI: needs SerialEM 4.3 and a connection to the UTAPI loader service
        try:
            sem.StartTry(1)
            loaded_slot = sem.ReportLoadedSlot()
        except (sem.SEMerror, AttributeError):  # AttributeError: command missing from Python module before SerialEM 4.3
            return None
        finally:
            sem.EndTry()

        if isinstance(loaded_slot, (list, tuple)):  # Reports slot and 0
            loaded_slot = loaded_slot[0]
        if loaded_slot is None or loaded_slot < 0:
            return None
        return int(loaded_slot)

    def loadGrid(self, grid_slot):
        """Loads grid from autoloader slot. Returns False if SerialEM reports another slot on the stage afterwards."""

        if not len(self.autoloader):
            self.checkAutoloader()

        # Initiate loading
        if grid_slot != self.loaded_grid:
            log(f"Loading grid [{self.autoloader[grid_slot]}] from slot {grid_slot}...")
            sem.LoadCartridge(grid_slot)

            # Check that the grid arrived on the stage (if SerialEM can tell)
            loaded_slot = self.reportLoadedSlot()
            if loaded_slot is not None and loaded_slot != grid_slot:
                log(f"ERROR: Grid [{self.autoloader[grid_slot]}] from slot {grid_slot} was not loaded! SerialEM reports {'slot ' + str(loaded_slot) if loaded_slot else 'no autoloader grid'} on the stage.")
                self.loaded_grid = loaded_slot if loaded_slot else None
                return False
            self.loaded_grid = grid_slot
        else:
            log(f"Grid [{self.autoloader[grid_slot]}] is already loaded.")
        return True

    def unloadGrid(self):
        """Unloads the current grid from the stage."""
        if self.loaded_grid:
            log(f"Unloading grid [{self.autoloader[self.loaded_grid]}]...")
            sem.UnloadCartridge()
            self.loaded_grid = None
        else:
            log(f"WARNING: No grid currently loaded.")

    def realignGrid(self, nav: Navigator, map_id: int):
        """Realigns grid to previously taken whole grid map and transforms nav items accordingly."""

        # Get coords of grid map
        initial_coords = nav.items[map_id].stage

        # Run realignment routine
        start = time.time()
        sem.RealignReloadedGrid(map_id + 1, 0, 0, 0, 1)
        log(f"DEBUG: Realignment took {time.time() - start} seconds.")

        nav.pull()
        new_coords = nav.items[map_id].stage
        if not np.array_equal(initial_coords, new_coords):
            log(f"WARNING: Grid was realigned to previously collected whole grid map. Targets selected previously might still be subject to residual shifts. Please check the realign to item procedure before starting data collection.")
            return
        log(f"ERROR: Grid realignment took too long. Please check the realignment manually before starting data collection.")

    ### Complex actions

    def collectViewBeamTiltPair(self, beam_tilt_mrad, tilt_x: int=1, tilt_y: int=0, file_path=None):
        """Collects pair of View images with +/- beam tilt in mrad."""

        current_beam_tilt = np.array(sem.ReportBeamTilt())

        if isinstance(beam_tilt_mrad, (float, int)):
            applied_beam_tilt = beam_tilt_mrad * np.array([tilt_x, tilt_y]) / np.linalg.norm(np.array([tilt_x, tilt_y]))
        elif isinstance(beam_tilt_mrad, (list, tuple, np.ndarray)):
            applied_beam_tilt = beam_tilt_mrad
        else:
            log(f"ERROR: Beam tilt value not recognized!")
            return None, None

        if file_path:
            if not file_path.exists():
                sem.OpenNewFile(str(file_path))
            else:
                usem.openOldFile(file_path)
        
        energy_filter = self.energy_filter
        if energy_filter[0]:
            self.setEnergyFilter(0, *energy_filter[1:])
        sem.SetBeamTilt(*(current_beam_tilt - applied_beam_tilt))
        sem.SetBeamBlank(0)
        sem.V()
        sem.SetBeamBlank(1)

        # Roll buffers
        Buffer.rollBuffers()

        if file_path:
            sem.S()
        
        sem.SetBeamTilt(*(current_beam_tilt + applied_beam_tilt))
        sem.SetBeamBlank(0)
        sem.V()
        sem.SetBeamBlank(1)
        if energy_filter[0]:
            self.setEnergyFilter(*energy_filter)

        # Roll buffers
        Buffer.rollBuffers()

        if file_path:
            sem.S()
            sem.CloseFile()
        
        sem.SetBeamTilt(*current_beam_tilt)

        buf2, buf1 = Buffer("A"), Buffer("B")
        buf1.imgFromBuffer()
        buf2.imgFromBuffer()

        return buf1, buf2

    def collectFullMontage(self, imaging_params, model, overlap):
        """Collects full grid montage."""

        if not len(self.autoloader):
            self.checkAutoloader()

        grid_name = self.autoloader[self.loaded_grid]

        self.changeImagingState(imaging_params.WG_image_state, low_dose_expected=False)
        self.changeC2Aperture(config.c2_apertures[0])
        if self.low_dose:
            log("WARNING: Whole grid montage image state is in Low Dose! This might result in unreasonably large grid maps.")

        # Figure out appropriate binning to get close to model pix size
        pix_size = sem.CameraProperties()[4] # nm/px
        binning = 1
        while model.pix_size / (pix_size * binning) > 2:
            binning *= 2
        if binning > 2:
            log(f"WARNING: Whole grid montage could be binned by {binning}. Consider using a smaller mag to safe time in the future!")
        #sem.NoMessageBoxOnError(1)
        #sem.SetBinning("R", binning)
        binning = sem.ReportBinning("R") # Temporarily disable setting of binning due to error message in Log

        # Save pix size
        imaging_params.WG_pix_size = pix_size * binning

        # Setup montage
        sem.SetupFullMontage(overlap, grid_name + ".mrc")
        #sem.NoMessageBoxOnError(0) # might have to be moved lower down

        # Make sure stage is ready (sometimes stage is busy error popped up when starting montage)
        while sem.ReportStageBusy():
            sem.Delay(1, "s")

        # Collect montage
        log(f"Collecting low mag whole grid montage...")
        sem.SetBeamBlank(0)
        sem.M()
        sem.SetBeamBlank(1)
        log(f"Making new map from montage...")
        map_id = int(sem.NewMap(0, grid_name + ".mrc")) - 1
        sem.CloseFile()

        sem.ChangeItemLabel(map_id + 1, grid_name[:6])
        if len(grid_name) > 6:
            log(f"WARNING: Grid name [{grid_name}] will be truncated [{grid_name[:6]}] for labels in the Navigator.")

        return map_id

    def collectPolygonMontage(self, poly_id, file, overlap, max_block_is=0):
        """Collects montage at polygon using View mode.

        max_block_is: maximum image shift [microns] for image shift in blocks, 0 keeps the setting of the Montage Setup dialog.
        """

        self.changeLowDoseArea("V")

        # Setup frame name for View frames (Cannot activate frame saving from script at the moment.)
        sem.SetFrameBaseName(0, 1, 0, "View_" + file.name) # change frame name

        # Setup polygon montage
        sem.ParamSetToUseForMontage(2)
        sem.SetMontPanelParams(1, 1, 1, 1)      # check all Montage control panel options

        # Overlap in pixels (fraction of the short camera side, at most half a frame as required by SetMontageParams)
        if not 0 < overlap < 0.5:
            log(f"WARNING: Montage overlap of {overlap} is outside of the allowed range (0-0.5). Using {float(np.clip(overlap, 0.01, 0.49))} instead.")
            overlap = float(np.clip(overlap, 0.01, 0.49))
        overlap_px = int(overlap * min(self.camera_dims))

        # Fit montage with the overlap acquired below: the fit determines the number of pieces and uses factor * long camera side
        # (#O = 0 would use the factor from the Montage Setup dialog)
        overlap_factor = float(np.clip(overlap_px / max(self.camera_dims), 0.01, 0.49))
        try:
            sem.StartTry(1)
            sem.SetupPolygonMontage(poly_id + 1, overlap_factor, str(file))
        except sem.SEMerror as err:
            # Minimum overlap is the larger of the factor and the minimum overlap in microns (Montage Setup dialog, not settable by script)
            log(f"ERROR: Montage for [{file.stem}] could not be set up: {str(err).strip()}")
            log(f"ERROR: If the View field of view is small (high View magnification), the minimum overlap in microns in the Montage Setup dialog might exceed half a View image. Please lower it (e.g. to 1-2 microns) and run SPACEtomo again.")
            raise
        finally:
            sem.EndTry()
        if max_block_is > 0:
            log(f"DEBUG: Using image shift in blocks up to {max_block_is} microns.")
            sem.SetMontageParams(2, overlap_px, overlap_px, *self.camera_dims, 0, 1, float(max_block_is)) # stage move with image shift in blocks, overlap X, overlap Y, piece size X, piece size Y, skip correlation, binning, max image shift
        else:
            sem.SetMontageParams(-1, overlap_px, overlap_px, *self.camera_dims, 0, 1) # stage move, overlap X, overlap Y, piece size X, piece size Y, skip correlation, binning

        pieces = int(sem.ReportNumMontagePieces())
        log(f"Collecting medium mag montage at [{file.stem}] ({pieces} pieces)...")
        sem.SetBeamBlank(0)
        sem.M()
        sem.SetBeamBlank(1)
        log(f"Making new map from montage...")
        map_id = int(sem.NewMap(0, file.name)) - 1
        sem.CloseFile()

        return map_id


class ImagingParams:
    """Previously MicParams."""
    
    file_name = "mic_params.json"

    def __init__(self, WG_image_state, IM_image_state, MM_image_state, file_dir=None):

        # User settings
        self.WG_image_state = WG_image_state
        self.IM_image_state = IM_image_state
        self.MM_image_state = MM_image_state

        # Initialize all attributes
        self.IS_limit = None
        self.cam_dims = np.zeros(2, dtype=int)

        # LM properties
        self.WG_pix_size = None
        self.IM_pix_size = None

        # Mag independent properties
        self.s2ss_matrix = None

        # View properties
        self.view_pix_size = None
        self.view_c2ss_matrix = None
        self.view_ss2is_matrix = None           # Should be independent between mags, but different for LM, so safe both, view and rec, to be safe
        self.view_ta_rotation = None
        self.view_rotM = None
        self.view_beam_diameter = None
        self.view_mag_index = None              # Needed to stamp virtual View maps created from non-View montages

        # Rec properties
        self.rec_pix_size = None
        self.rec_c2ss_matrix = None
        self.rec_ss2is_matrix = None
        self.rec_ta_rotation = None
        self.rec_rotM = None
        self.rec_beam_diameter = None
        self.rec_mag_index = None

        # Focus properties
        self.focus_pix_size = None
        self.focus_c2ss_matrix = None
        self.focus_ss2is_matrix = None
        self.focus_ta_rotation = None
        self.focus_rotM = None
        self.focus_beam_diameter = None
        self.focus_mag_index = None

        # Search properties
        self.search_pix_size = None
        self.search_c2ss_matrix = None
        self.search_ss2is_matrix = None
        self.search_ta_rotation = None
        self.search_rotM = None
        self.search_beam_diameter = None
        self.search_mag_index = None

        # Read and overwrite params with values from file
        if file_dir and (file_dir / self.file_name).exists():
            self.readFromFile(Path(file_dir))
            self._fill_defaults()
            log(f"NOTE: Instantiated imaging parameters from {self.file_name} in {file_dir}!")
        else:
            log(f"NOTE: Instantiated blank imaging paramters because no {self.file_name} was found.")

    def _fill_defaults(self):
        """Fill in missing focus params from rec and missing search params from view (backwards compatibility)."""
        for attr in ["pix_size", "c2ss_matrix", "ss2is_matrix", "ta_rotation", "rotM", "beam_diameter", "mag_index"]:
            if getattr(self, f"focus_{attr}") is None and getattr(self, f"rec_{attr}") is not None:
                setattr(self, f"focus_{attr}", getattr(self, f"rec_{attr}"))
            if getattr(self, f"search_{attr}") is None and getattr(self, f"view_{attr}") is not None:
                setattr(self, f"search_{attr}", getattr(self, f"view_{attr}"))

    def checkMapArea(self, map_pix_size, tol=0.05):
        """Identifies whether a manually collected map matches the View or Search LD area by pixel size.

        Returns "V", "S", or None (and logs a warning) if it matches neither.
        tol is the allowed fractional deviation in pixel size.
        """
        for area, area_pix_size in (("V", self.view_pix_size), ("S", self.search_pix_size)):
            if area_pix_size is not None and abs(map_pix_size - area_pix_size) / area_pix_size <= tol:
                log(f"NOTE: Map pixel size ({map_pix_size:.3f} nm/px) matches {area} mode.")
                return area
        log(f"WARNING: Map pixel size ({map_pix_size:.3f} nm/px) matches neither View "
            f"({self.view_pix_size} nm/px) nor Search ({self.search_pix_size} nm/px) mode! "
            f"Manual target setup assumes a View or Search montage — geometry and virtual maps may be inaccurate.")
        return None

    def restoreMMState(self, microscope: Microscope, area):
        """Goes to the MM imaging state (or turns on Low Dose with its current presets if no MM imaging state was given) and to the Low Dose area."""

        microscope.changeImagingState(self.MM_image_state, low_dose_expected=True)
        if self.MM_image_state:     # Without imaging state, the operator set up the conditions
            microscope.changeC2Aperture(config.c2_apertures[2])
        microscope.changeLowDoseArea(area)

    def getMMParams(self, microscope: Microscope):
        """Gets View, Search, Record and Focus parameters of the MM imaging state (or of the current Low Dose presets)."""

        self.restoreMMState(microscope, "V")
        self.getViewParams(microscope)
        self.getSearchParams(microscope)
        microscope.changeLowDoseArea("R")
        self.getRecParams(microscope)
        self.getFocusParams(microscope)

    @serialem_check
    def getViewParams(self, microscope: Microscope, final_attempt=False):

        # TODO:
        # - Check if GetLowDoseAreaParams area var command is available
        # - Use GetLowDoseAreaParams to get all params in one go
        # - Fallback to manual retrieval if command not available
        """
        ld_params = usem.getLowDoseParams("V")
        if ld_params is not None:
            self.cam_dims = microscope.camera_dims



            matrices = microscope.getMatrices(ld_params["mag_index"])
            self.s2ss_matrix = matrices["s2ss"]
            self.view_c2ss_matrix = matrices["c2ss"]
            self.view_ss2is_matrix = matrices["ss2is"]
            self.view_ta_rotation = 90 - np.degrees(np.arctan(self.view_c2ss_matrix[0, 1] / self.view_c2ss_matrix[0, 0]))
            self.view_rotM = np.array([[np.cos(np.radians(self.view_ta_rotation)), np.sin(np.radians(self.view_ta_rotation))], [-np.sin(np.radians(self.view_ta_rotation)), np.cos(np.radians(self.view_ta_rotation))]])
            self.view_beam_diameter = microscope.beam_size

            return
        """

        if microscope.low_dose and microscope.low_dose_area == "V":
            self.cam_dims = microscope.camera_dims

            self.view_pix_size = microscope.camera_pix_size
            matrices = microscope.getMatrices()
            self.s2ss_matrix = matrices["s2ss"]
            self.view_c2ss_matrix = matrices["c2ss"]
            self.view_ss2is_matrix = matrices["ss2is"]
            self.view_ta_rotation = 90 - np.degrees(np.arctan(self.view_c2ss_matrix[0, 1] / self.view_c2ss_matrix[0, 0]))
            self.view_rotM = np.array([[np.cos(np.radians(self.view_ta_rotation)), np.sin(np.radians(self.view_ta_rotation))], [-np.sin(np.radians(self.view_ta_rotation)), np.cos(np.radians(self.view_ta_rotation))]])
            self.view_beam_diameter = microscope.beam_size
            self.view_mag_index = microscope.mag_index      # Needed to stamp virtual View maps created from non-View montages (SerialEM 4.3+)
        else:
            if not final_attempt:
                log(f"WARNING: Cannot get View parameters in current Low Dose state {microscope.low_dose}, {microscope.low_dose_area}. Trying to switch to medium mag imaging state...")
                self.restoreMMState(microscope, "V")
                self.getViewParams(microscope, final_attempt=True)
            else:
                log(f"ERROR: Cannot get View parameters in current Low Dose state {microscope.low_dose}, {microscope.low_dose_area}. Check your imaging state settings!")
                sys.exit()


    @serialem_check
    def getRecParams(self, microscope: Microscope, final_attempt=False):

        if microscope.low_dose and microscope.low_dose_area == "R":
            self.cam_dims = microscope.camera_dims

            self.rec_pix_size = microscope.camera_pix_size
            matrices = microscope.getMatrices()
            self.s2ss_matrix = matrices["s2ss"]
            self.rec_c2ss_matrix = matrices["c2ss"]
            self.rec_ss2is_matrix = matrices["ss2is"]
            self.rec_ta_rotation = 90 - np.degrees(np.arctan(self.rec_c2ss_matrix[0, 1] / self.rec_c2ss_matrix[0, 0]))
            self.rec_rotM = np.array([[np.cos(np.radians(self.rec_ta_rotation)), np.sin(np.radians(self.rec_ta_rotation))], [-np.sin(np.radians(self.rec_ta_rotation)), np.cos(np.radians(self.rec_ta_rotation))]])
            self.rec_beam_diameter = microscope.beam_size
            self.rec_mag_index = microscope.mag_index

            if self.rec_beam_diameter < 0:
                log(f"ERROR: Illuminated area/beam diameter is negative! Please check your imaging state setup!")
                sys.exit()
        else:
            if not final_attempt:
                log(f"WARNING: Cannot get Record parameters in current Low Dose state {microscope.low_dose}, {microscope.low_dose_area}. Trying to switch to medium mag imaging state...")
                self.restoreMMState(microscope, "R")
                self.getRecParams(microscope, final_attempt=True)
            else:
                log(f"ERROR: Cannot get Record parameters in current Low Dose state {microscope.low_dose}, {microscope.low_dose_area}. Check your imaging state settings!")
                sys.exit()

    @serialem_check
    def getFocusParams(self, microscope: Microscope, final_attempt=False):

        # Check if Focus mag differs from Rec
        rec_pix_size = sem.ReportCurrentPixelSize("R") / sem.ReportBinning("R")
        focus_pix_size = sem.ReportCurrentPixelSize("F") / sem.ReportBinning("F")

        if rec_pix_size != focus_pix_size:
            microscope.changeLowDoseArea("F")

            if microscope.low_dose and microscope.low_dose_area == "F":
                self.cam_dims = microscope.camera_dims

                self.focus_pix_size = microscope.camera_pix_size
                matrices = microscope.getMatrices()
                self.s2ss_matrix = matrices["s2ss"]
                self.focus_c2ss_matrix = matrices["c2ss"]
                self.focus_ss2is_matrix = matrices["ss2is"]
                self.focus_ta_rotation = 90 - np.degrees(np.arctan(self.focus_c2ss_matrix[0, 1] / self.focus_c2ss_matrix[0, 0]))
                self.focus_rotM = np.array([[np.cos(np.radians(self.focus_ta_rotation)), np.sin(np.radians(self.focus_ta_rotation))], [-np.sin(np.radians(self.focus_ta_rotation)), np.cos(np.radians(self.focus_ta_rotation))]])
                self.focus_beam_diameter = microscope.beam_size
                self.focus_mag_index = microscope.mag_index

                if self.focus_beam_diameter < 0:
                    log(f"ERROR: Illuminated area/beam diameter is negative! Please check your imaging state setup!")
                    sys.exit()
                return
            else:
                if not final_attempt:
                    log(f"WARNING: Cannot get Focus parameters in current Low Dose state {microscope.low_dose}, {microscope.low_dose_area}. Trying to switch to medium mag imaging state...")
                    self.restoreMMState(microscope, "F")
                    self.getFocusParams(microscope, final_attempt=True)
                    return

        # Use Rec params as backup
        self.focus_pix_size = self.rec_pix_size
        self.focus_c2ss_matrix = self.rec_c2ss_matrix
        self.focus_ss2is_matrix = self.rec_ss2is_matrix
        self.focus_ta_rotation = self.rec_ta_rotation
        self.focus_rotM = self.rec_rotM
        self.focus_beam_diameter = self.rec_beam_diameter
        self.focus_mag_index = self.rec_mag_index

    @serialem_check
    def getSearchParams(self, microscope: Microscope, final_attempt=False):

        # Check if Focus mag differs from Rec
        view_pix_size = sem.ReportCurrentPixelSize("V") / sem.ReportBinning("V")
        search_pix_size = sem.ReportCurrentPixelSize("S") / sem.ReportBinning("S")

        if search_pix_size != view_pix_size:
            microscope.changeLowDoseArea("S")

            if microscope.low_dose and microscope.low_dose_area == "S":
                self.cam_dims = microscope.camera_dims

                self.search_pix_size = microscope.camera_pix_size
                matrices = microscope.getMatrices()
                self.s2ss_matrix = matrices["s2ss"]
                self.search_c2ss_matrix = matrices["c2ss"]
                self.search_ss2is_matrix = matrices["ss2is"]
                self.search_ta_rotation = 90 - np.degrees(np.arctan(self.search_c2ss_matrix[0, 1] / self.search_c2ss_matrix[0, 0]))
                self.search_rotM = np.array([[np.cos(np.radians(self.search_ta_rotation)), np.sin(np.radians(self.search_ta_rotation))], [-np.sin(np.radians(self.search_ta_rotation)), np.cos(np.radians(self.search_ta_rotation))]])
                self.search_beam_diameter = microscope.beam_size
                self.search_mag_index = microscope.mag_index

                if self.search_beam_diameter < 0:
                    log(f"ERROR: Illuminated area/beam diameter is negative! Please check your imaging state setup!")
                    sys.exit()
                return
            else:
                if not final_attempt:
                    log(f"WARNING: Cannot get Search parameters in current Low Dose state {microscope.low_dose}, {microscope.low_dose_area}. Trying to switch to medium mag imaging state...")
                    self.restoreMMState(microscope, "S")
                    self.getSearchParams(microscope, final_attempt=True)
                    return

        # Use View params as backup
        self.search_pix_size = self.view_pix_size
        self.search_c2ss_matrix = self.view_c2ss_matrix
        self.search_ss2is_matrix = self.view_ss2is_matrix
        self.search_ta_rotation = self.view_ta_rotation
        self.search_rotM = self.view_rotM
        self.search_beam_diameter = self.view_beam_diameter
        self.search_mag_index = self.view_mag_index

    def export(self, dir):
        params_file = Path(dir) / self.file_name
        with open(params_file, "w+") as f:
             json.dump(vars(self), f, indent=4, default=utils.convertToTaggedString)
        log(f"NOTE: Saved imaging parameters at {params_file}")
        
    def readFromFile(self, dir):
        params_file = Path(dir) / self.file_name
        with open(params_file, "r") as f:
            params = json.load(f, object_hook=utils.revertTaggedString)

        # Check if imaging states are the same, discard loaded params if not
        if ((self.WG_image_state and self.WG_image_state != params["WG_image_state"]) 
            or (self.IM_image_state and self.IM_image_state != params["IM_image_state"]) 
            or (self.MM_image_state and self.MM_image_state != params["MM_image_state"])):
            log(f"WARNING: Given imaging states do not match saved parameters file [{params_file}]! Skipping reading parameters from file...")
            return

        for key, value in params.items():
            vars(self)[key] = value
        log(f"NOTE: Read imaging parameters from {params_file}.")
