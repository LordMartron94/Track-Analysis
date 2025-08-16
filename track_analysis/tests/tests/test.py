import time
from typing import Tuple, Dict, Any

from track_analysis.components.track_analysis.doctor.doctor import Doctor
from track_analysis.tests.constants import LOGGER


# --- 1. Define Mock Algorithm Functions & Accuracy Checks ---

# For this test, each function is self-contained. A real-world scenario might
# involve class methods that share state.

def step1_diagnose_slower() -> Dict[str, Any]:
    """Simulates a slower data loading step for the algorithm under diagnosis."""
    time.sleep(0.1)  # Simulate slower I/O
    return {"id": 1, "value": 100, "config": "A"}


def step1_reference_faster() -> Dict[str, Any]:
    """Simulates a faster, correct data loading step for the reference algorithm."""
    time.sleep(0.05)
    return {"id": 1, "value": 100, "config": "A"}


def check_step1_accuracy(output_a: dict, output_b: dict) -> Tuple[bool, str]:
    """Accuracy check for step 1. This step should pass."""
    is_match = output_a == output_b
    reason = "" if is_match else f"Data mismatch. Got A={output_a}, B={output_b}"
    return is_match, reason


def step2_diagnose_buggy() -> int:
    """Simulates a processing step with an intentional logic error."""
    time.sleep(0.2)
    # Intentionally introduce a bug for the accuracy check to catch
    return 201


def step2_reference_correct() -> int:
    """Simulates a correct and faster processing step."""
    time.sleep(0.15)
    return 200


def check_step2_accuracy(output_a: int, output_b: int) -> Tuple[bool, str]:
    """Accuracy check for step 2. This step is designed to fail."""
    is_match = output_a == output_b
    reason = "" if is_match else f"Processing mismatch. Expected {output_b}, but got {output_a}"
    return is_match, reason


# --- Main execution block ---

if __name__ == "__main__":
    logger = LOGGER
    logger.info("Initializing Algorithm Doctor for a test run...", separator="TestRunner")
    doctor = Doctor(logger)

    # --- 2. PREPARATION: Create and add algorithm steps ---
    logger.info("Preparing algorithm steps for diagnosis...", separator="TestRunner")

    # Create the first step: Data Loading (designed to pass accuracy but be slower)
    step1 = Doctor.preparation_algorithm_step_create(
        step_name="Data Loading",
        to_diagnose_funcs=[step1_diagnose_slower],
        reference_funcs=[step1_reference_faster],
        accuracy_func=check_step1_accuracy
    )

    # Create the second step: Data Processing (designed to fail accuracy and be slower)
    step2 = Doctor.preparation_algorithm_step_create(
        step_name="Data Processing",
        to_diagnose_funcs=[step2_diagnose_buggy],
        reference_funcs=[step2_reference_correct],
        accuracy_func=check_step2_accuracy
    )

    # Add the defined steps to the doctor instance
    doctor.preparation_algorithm_steps_add([step1, step2])
    logger.info("Steps have been added to the Doctor.", separator="TestRunner")

    # --- 3. DIAGNOSIS: Run the different reports ---

    # A) Comprehensive Report (Accuracy + Timing)
    logger.info("\n--- Running Comprehensive Report ---", separator="TestRunner")
    doctor.diagnosis_comprehensive_report_log()

    # B) Time-Only Report
    logger.info("\n--- Running Time-Only Report ---", separator="TestRunner")
    doctor.diagnosis_time_only_report_log()

    # C) Accuracy-Only Report
    logger.info("\n--- Running Accuracy-Only Report ---", separator="TestRunner")
    doctor.diagnosis_accuracy_only_report_log()

    # --- 4. CLEANUP: Demonstrate clearing the steps ---
    logger.info("\n--- Cleaning up ---", separator="TestRunner")
    doctor.preparation_algorithm_steps_clear()
    # This uses a private member for demonstration; in practice, you wouldn't do this.
    logger.info(f"Steps cleared. Current step count: {len(doctor._algorithm_steps)}", separator="TestRunner")
