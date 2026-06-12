
import pandas as pd
import numpy as np

def generate_steel_plant_data(n=2000, seed=42):
    np.random.seed(seed)
    machine_types  = np.random.choice(["Blast Furnace","Rolling Mill","Continuous Caster","Hot Strip Mill"], n, p=[0.25,0.35,0.20,0.20])
    air_temp       = np.random.normal(300, 5, n)
    process_temp   = air_temp + np.random.normal(10, 2, n)
    rpm            = np.random.normal(1500, 150, n)
    torque         = np.random.normal(40, 8, n)
    tool_wear      = np.random.uniform(0, 250, n)
    heat_fail       = ((process_temp - air_temp < 8.6) & (rpm * torque < 3500)).astype(int)
    power_fail      = ((rpm * torque * (2 * 3.14159 / 60) < 3500) & (np.random.rand(n) < 0.05)).astype(int)
    overstrain_fail = ((tool_wear > 200) & (torque > 50)).astype(int)
    wear_fail       = ((tool_wear > 220) & (np.random.rand(n) < 0.1)).astype(int)
    random_fail     = (np.random.rand(n) < 0.002).astype(int)
    machine_fail    = ((heat_fail | power_fail | overstrain_fail | wear_fail | random_fail) > 0).astype(int)
    return pd.DataFrame({
        "Machine_ID"        : [f"M-{str(i+1).zfill(4)}" for i in range(n)],
        "Machine_Type"      : machine_types,
        "Air_Temp_K"        : air_temp.round(2),
        "Process_Temp_K"    : process_temp.round(2),
        "Rotational_Speed"  : rpm.round(0).astype(int),
        "Torque_Nm"         : torque.round(2),
        "Tool_Wear_Min"     : tool_wear.round(0).astype(int),
        "Heat_Failure"      : heat_fail,
        "Power_Failure"     : power_fail,
        "Overstrain_Failure": overstrain_fail,
        "Wear_Failure"      : wear_fail,
        "Machine_Failure"   : machine_fail,
    })
