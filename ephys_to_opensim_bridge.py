import subprocess
import sys
import os
import socket
import struct
import numpy as np
import imufusion

WORK_DIR = r"C:\Users\mingyu\Documents\Open-Sim--Bio-Mech"
OPENSIM_CMD = r"C:\OpenSim 4.5\bin\opensim-cmd.exe"

OFFLINE_SETUP_XML  = "lab_sensor0_imuIK_Setup.xml"
OFFLINE_OUTPUT     = "lab_knee_tibia_motion.sto"

EPHYS_SETUP_XML    = "ephys_imuIK_Setup.xml"
EPHYS_ORIENTATIONS = "ephys_live_orientations.sto"
EPHYS_OUTPUT       = "ephys_live_motion.sto"

SENSOR_NAME = "tibia_r_imu"
SAMPLE_RATE = 100.0          # Hz — must match Open Ephys stream rate

UDP_HOST = "0.0.0.0"
UDP_PORT = 5000


# ── Offline pipeline ──────────────────────────────────────────────────────────

def generate_orientations():
    print("[1/2] Converting imu_sample_data.csv -> lab_knee_tibia_orientations.sto ...")
    result = subprocess.run(
        [sys.executable, "convert_lab_csv_to_opensense.py"],
        cwd=WORK_DIR, capture_output=True, text=True,
    )
    if result.stdout:
        print(result.stdout.strip())
    if result.returncode != 0:
        print("ERROR:", result.stderr.strip())
        return False
    return True


def run_opensim_ik(setup_xml):
    print(f"Running OpenSim IK: {setup_xml} ...")
    result = subprocess.run(
        [OPENSIM_CMD, "run-tool", setup_xml],
        cwd=WORK_DIR, capture_output=True, text=True,
    )
    if result.returncode != 0:
        print("ERROR:", result.stderr.strip())
        return False
    print("IK complete.")
    return True


def run_offline():
    os.chdir(WORK_DIR)
    if not generate_orientations():
        sys.exit(1)
    if not run_opensim_ik(OFFLINE_SETUP_XML):
        sys.exit(1)
    path = os.path.join(WORK_DIR, OFFLINE_OUTPUT)
    print(f"\nDone. {OFFLINE_OUTPUT} {'created.' if os.path.exists(path) else 'NOT FOUND.'}")


# ── Step 4: accel/gyro → quaternion → .sto ───────────────────────────────────

def samples_to_sto(timestamps, quaternions, path, sensor_name):
    with open(path, "w") as f:
        f.write("DataRate=100.000000\n")
        f.write("DataType=Quaternion\n")
        f.write("version=3\n")
        f.write("OpenSimVersion=4.1\n")
        f.write("endheader\n")
        f.write(f"time\t{sensor_name}\n")
        for t, q in zip(timestamps, quaternions):
            qw, qx, qy, qz = q
            f.write(f"{t:.6f}\t{qw:.15g},{qx:.15g},{qy:.15g},{qz:.15g}\n")
    print(f"Wrote {len(timestamps)} rows -> {path}")


def ahrs_to_quaternions(accel_list, gyro_list):
    """Run Fusion AHRS on raw accel (g) / gyro (deg/s) lists -> quaternion array."""
    ahrs = imufusion.Ahrs()
    ahrs.settings = imufusion.Settings(
        imufusion.Convention.NWU,
        gain=0.5,
        gyroscope_range=2000,
        acceleration_rejection=10,
        magnetic_rejection=0,
        recovery_trigger_period=int(SAMPLE_RATE * 5),
    )
    offset = imufusion.Offset(int(SAMPLE_RATE))

    quaternions = []
    dt = 1.0 / SAMPLE_RATE

    for acc, gyr in zip(accel_list, gyro_list):
        gyr_cal = offset.update(np.array(gyr, dtype=np.float64))
        ahrs.update_no_magnetometer(
            np.array(gyr_cal, dtype=np.float64),
            np.array(acc, dtype=np.float64),
            dt,
        )
        q = ahrs.quaternion
        quaternions.append([q.w, q.x, q.y, q.z])

    return quaternions


# ── Step 3+4: UDP listener that collects and converts ─────────────────────────

def listen_udp():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((UDP_HOST, UDP_PORT))
    print(f"Listening on UDP {UDP_HOST}:{UDP_PORT}")
    print("Press Ctrl+C to stop and run OpenSim IK on collected data.\n")

    accel_list = []
    gyro_list  = []
    sample_count = 0

    try:
        while True:
            data, addr = sock.recvfrom(4096)
            n_floats = len(data) // 4
            if n_floats < 6:
                print(f"Short packet ({len(data)} bytes) from {addr} — skipped")
                continue

            values = struct.unpack(f"{n_floats}f", data[:n_floats * 4])
            ax, ay, az = values[0], values[1], values[2]
            gx, gy, gz = values[3], values[4], values[5]

            accel_list.append([ax, ay, az])
            gyro_list.append([gx, gy, gz])
            sample_count += 1

            print(f"Received packet  sample={sample_count}  "
                  f"a=({ax:.2f},{ay:.2f},{az:.2f})  "
                  f"g=({gx:.2f},{gy:.2f},{gz:.2f})")

    except KeyboardInterrupt:
        print(f"\nStopped. Collected {sample_count} samples.")

    if sample_count < 2:
        print("Not enough data to run IK. Exiting.")
        return

    # Step 4 — convert to .sto
    print("\n[Step 4] Running Fusion AHRS -> quaternions ...")
    quaternions = ahrs_to_quaternions(accel_list, gyro_list)
    dt = 1.0 / SAMPLE_RATE
    timestamps = [i * dt for i in range(sample_count)]
    sto_path = os.path.join(WORK_DIR, EPHYS_ORIENTATIONS)
    samples_to_sto(timestamps, quaternions, sto_path, SENSOR_NAME)

    # Step 5 — run IK with ephys XML
    ensure_ephys_xml()
    print("\n[Step 5] Running OpenSim IK on ephys data ...")
    os.chdir(WORK_DIR)
    if run_opensim_ik(EPHYS_SETUP_XML):
        path = os.path.join(WORK_DIR, EPHYS_OUTPUT)
        print(f"\nDone. {EPHYS_OUTPUT} {'created.' if os.path.exists(path) else 'NOT FOUND.'}")


# ── Step 5: create ephys_imuIK_Setup.xml if missing ──────────────────────────

def ensure_ephys_xml():
    path = os.path.join(WORK_DIR, EPHYS_SETUP_XML)
    if os.path.exists(path):
        return
    content = f"""<?xml version="1.0" encoding="UTF-8" ?>
<OpenSimDocument Version="40000">
\t<IMUInverseKinematicsTool>
\t\t<model_file>Rajagopal2015_opensense_calibrated.osim</model_file>
\t\t<results_directory>.</results_directory>
\t\t<time_range>0 999</time_range>
\t\t<output_motion_file>{EPHYS_OUTPUT}</output_motion_file>
\t\t<report_errors>false</report_errors>
\t\t<sensor_to_opensim_rotations>-1.5707963267948966 0 0</sensor_to_opensim_rotations>
\t\t<orientations_file>{EPHYS_ORIENTATIONS}</orientations_file>
\t</IMUInverseKinematicsTool>
</OpenSimDocument>"""
    with open(path, "w") as f:
        f.write(content)
    print(f"Created {EPHYS_SETUP_XML}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "listen"

    if mode == "offline":
        run_offline()
    elif mode == "listen":
        listen_udp()
    else:
        print("Usage:")
        print("  python ephys_to_opensim_bridge.py           # listen for Open Ephys UDP")
        print("  python ephys_to_opensim_bridge.py offline   # run existing pipeline")
