import pandas as pd
import numpy as np

# pandas는 CSV 읽고 표처럼 다루는 용도.
# numpy는 quaternion 계산, normalize 계산하는 용도.

INPUT_CSV = "imu_sample_data.csv"
OUTPUT_STO = "lab_knee_tibia_orientations.sto"

# 읽을 파일 = imu_sample_data.csv
# 만들 파일 = lab_knee_tibia_orientations.sto

OPENSENSE_SENSOR_NAME = "tibia_r_imu"

# 이 코드는 sensor0 데이터를 OpenSim에서:
# 오른쪽 정강이 IMU = tibia_r_imu 라고 부르게 만드는 것.
# 실제로 sensor0가 어디 붙었는지는 모르지만,
# 지금 test에서는 sensor0를 오른쪽 tibia 센서라고 가정한 것.

SCALE = 32768.0  # 센서/CSV용 큰 정수값 → OpenSense용 정상 quaternion 값

df = pd.read_csv(INPUT_CSV)  # imu_sample_data.csv를 읽어서 df라는 표로 저장함

q_cols = [
    "sensor0_MPU6050_qw",
    "sensor0_MPU6050_qx",
    "sensor0_MPU6050_qy",
    "sensor0_MPU6050_qz",
]

# quaternion 값이 전부 0인 row 제거
df = df[(df[q_cols].abs().sum(axis=1) != 0)].copy()

# OpenSim 시간이 0초부터 시작하도록 시간 재설정
df["time"] = df["elapsed_seconds"] - df["elapsed_seconds"].iloc[0]

# raw integer quaternion 값을 정상 decimal quaternion 값으로 변환
q = df[q_cols].to_numpy(dtype=float) / SCALE

# quaternion 길이를 1로 맞춤
q_norm = np.linalg.norm(q, axis=1)
q = q / q_norm[:, None]

# OpenSense가 읽을 수 있는 .sto 파일 생성
with open(OUTPUT_STO, "w") as f:
    f.write("DataRate=100.000000\n")
    f.write("DataType=Quaternion\n")
    f.write("version=3\n")
    f.write("OpenSimVersion=4.1\n")
    f.write("endheader\n")
    f.write(f"time\t{OPENSENSE_SENSOR_NAME}\n")

    for time_value, quat in zip(df["time"], q):
        qw, qx, qy, qz = quat
        quat_text = f"{qw:.15g},{qx:.15g},{qy:.15g},{qz:.15g}"
        f.write(f"{time_value:.6f}\t{quat_text}\n")

print(f"Created {OUTPUT_STO}")
print(f"Start time: {df['time'].iloc[0]:.2f} s")
print(f"End time: {df['time'].iloc[-1]:.2f} s")
print(f"Rows written: {len(df)}")

# 전체 흐름:
# 1. imu_sample_data.csv 읽음
# 2. sensor0 quaternion 4개 column 찾음
# 3. 이상한 0 quaternion row 제거
# 4. 시간을 0초부터 다시 맞춤
# 5. quaternion 값을 /32768 해서 정상 값으로 바꿈
# 6. quaternion 길이를 1로 normalize
# 7. OpenSense가 읽을 수 있는 .sto 파일로 저장