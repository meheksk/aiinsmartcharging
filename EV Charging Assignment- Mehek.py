#AI Smart Charging Optimisation Problem---Mehek SK, 251EC231

import pulp
import numpy as np


num_cars = 100
max_total_power = 80.0  # kW (Transformer bottleneck)
max_car_power = 11.0    # kW (Max onboard charger speed)
time_steps = list(range(24))  # 24-hour horizon (0 to 23)

# Mock 24-Hour Grid Prices ($/kWh) - Simulating 6:00 PM to 6:00 PM the next day
grid_prices = {#nighttime
    0: 0.40, 1: 0.45, 2: 0.45, 3: 0.40,  # Evening Peak
    4: 0.30, 5: 0.25, 6: 0.25, 7: 0.20,  # Night Shoulder
    8: 0.12, 9: 0.10, 10: 0.10, 11: 0.12, # Early Morning Off-Peak
    #daytime
    12: 0.15, 13: 0.20, 14: 0.25, 15: 0.35, # Morning Growth
    16: 0.40, 17: 0.50, 18: 0.45, 19: 0.40, # Afternoon Corporate
    20: 0.35, 21: 0.25, 22: 0.15, 23: 0.15  # Evening Off-Peak
}
#Mock 24-Hour Solar Generation (kW)
solar={
    0: 5.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0,            # Late Evening
    5: 0.0, 6: 0.0, 7: 0.0, 8: 0.0, 9: 0.0,            # Midnight
    10: 0.0, 11: 0.0, 12: 7.0, 13: 15.0, 14: 30.0,     # Morning
    15: 50.0, 16: 60.0, 17: 70.0, 18: 70.0, 19: 60.0,  # Afternoon Peak
    20: 50.0, 21: 35.0, 22: 25.0, 23: 10.0             # Evening 
}

# Tuning weights
lambda_1 = 1.0   # Minimize cost weight
lambda_2 = 3.0   # Priority satisfaction weight (bumped up to handle longer queues)

# Seed for reproducible random generation---100 cars
np.random.seed(101)

# Generate 24-hour resident profiles
car_tiers = {i: np.random.choice([1, 2, 3], p=[0.5, 0.3, 0.2]) for i in range(num_cars)} # 1=Eco, 2=Flex, 3=Express
car_hours_left = {i: np.random.randint(6, 25) for i in range(num_cars)}                 # Staying between 3 to 12 hours
car_e_req = {i: np.random.uniform(15.0, 65.0) for i in range(num_cars)}                 # Demanding up to 65 kWh overnight


prob = pulp.LpProblem("EV_24Hour_Smart_Charging", pulp.LpMinimize)

# P[i, t] = Power assigned to car i at hour t
P = pulp.LpVariable.dicts("Power_Allocation", 
                          ((i, t) for i in range(num_cars) for t in time_steps), 
                          lowBound=0, 
                          upBound=max_car_power, 
                          cat='Continuous')

for i in range(num_cars):
    #Constraint
    delivered_energy = pulp.lpSum(P[i, t] * 1.0 for t in time_steps if t < car_hours_left[i])
    prob += delivered_energy <= car_e_req[i], f"Battery_Cap_Car_{i}"
    # 20 percent minimum power to be filled in all vehicles
    min_floor_percentage = 0.20 
    prob += delivered_energy >= min_floor_percentage * car_e_req[i], f"Guaranteed_Floor_Car_{i}"
    #Constraint
    for t in time_steps:
        if t >= car_hours_left[i]:
            prob += P[i, t] == 0, f"Car_{i}_Gone_At_Hour_{t}"

W = {}
for i in range(num_cars):
    base_tier_weight = car_tiers[i] * 20  
    urgency_index = car_e_req[i] / car_hours_left[i]  # kWh needed / total hours parked
    W[i] = base_tier_weight + urgency_index

#Calculating grid power alone to the vehicle
Grid= pulp.LpVariable.dicts("Net_Grid_Draw",
                            ((i,t) for i in range(num_cars) for t in time_steps),
                            lowBound=0,
                            cat='Continuous')
# To ignore possibilities of negative prices
for i in range(num_cars):
    for t in time_steps:
        netgrid= P[i,t]-(solar[t]/num_cars)
        prob+=Grid[i,t]>=netgrid, f"Grid_Draw_Floor_Car_{i}_Hour_{t}"

#Considering solar power to be free...since it is not withdrawn from the grid
cost_term = pulp.lpSum(lambda_1 * grid_prices[t]* Grid[i, t] for i in range(num_cars) for t in time_steps)
priority_term = pulp.lpSum(lambda_2 * W[i] * P[i, t] for i in range(num_cars) for t in time_steps)

prob += cost_term - priority_term, "Total_Weighted_Cost"



# Constraint 1: Transformer Protection Cap (Strict 80 kW cap every single hour)
for t in time_steps:
    total_power=max_total_power + solar[t] #total available power is a sum of both
    prob += pulp.lpSum(P[i, t] for i in range(num_cars)) <= total_power, f"Transformer_Cap_Hour_{t}"


status = prob.solve(pulp.PULP_CBC_CMD(msg=False))

#Print statements to see the output we have generated.
print(f"Optimization Status: {pulp.LpStatus[status]}")
print("=" * 75)
print(f"{'Hour':<6}{'Grid Price ($/kWh)':<22}{'Total Allocated Load (kW)':<28}{'Status':<10}")
print("-" * 75)

# 1. Print the hourly grid overview
for t in time_steps:
    # Use a fallback of 0 if varValue returns None (solver failure protection)
    total_load = sum((P[i, t].varValue if P[i, t].varValue is not None else 0.0) for i in range(num_cars))
    reallimit=max_total_power + solar[t]
    status_msg = " MAX CAPACITY" if np.isclose(total_load, reallimit , atol=0.01) else "✅ Optimal"
    print(f"{t:<6}${grid_prices[t]:<21.2f}{total_load:<27.2f}{status_msg:<10}")

print("=" * 75)
print("\n--- DEEP DIVE: BEHAVIOR COMPONENT (100 Vehicles) ---")

# 2. Print a full 100-car detailed breakdown
for i in range(100):  
    tier_name = {1: "Eco", 2: "Flex", 3: "Express"}[car_tiers[i]]
    print(f"\n Vehicle #{i:02d} ({tier_name:<7} Tier) | Target: {car_e_req[i]:.1f} kWh | Parked Window: {car_hours_left[i]:02d} Hours")
    
    charging_log = []
    total_energy_delivered = 0.0
    total_price_paid= 0.0
    
    for t in time_steps:
        val = P[i, t].varValue
        grid_draw_val=Grid[i,t].varValue
        
        # Solver safety check
        if val is None:
            val = 0.0
        if grid_draw_val is None:
            grid_draw_val= 0.0
            
        # Fix: Check if power allocation is significantly greater than 0
        if val > 0.001: 
            charging_log.append(f"Hr {t} (${grid_prices[t]:.2f}): {val:.1f}kW")
            total_energy_delivered += val * 1.0  # Power * 1 hour step = kWh
            total_price_paid+=grid_draw_val*1.0*grid_prices[t]
            
    # If the log is still empty, explicitly state the car is waiting
    if not charging_log:
        print("  Allocations ->  Idle / Deferred")
        print(f" Summary -> Total Delivered: 0.0 | Total Cost: $0.0")
    else:
        print("  Allocations -> " + " | ".join(charging_log))
        print(f"  Summary     -> Total Delivered: {total_energy_delivered:.1f} / {car_e_req[i]:.1f} kWh | Total Cost: ${total_price_paid:.2f}")
    


