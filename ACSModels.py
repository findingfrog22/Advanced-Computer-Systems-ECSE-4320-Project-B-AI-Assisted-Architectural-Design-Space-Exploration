import pandas as pd

train = pd.read_csv("training_data\\Training_Data.csv");
test = pd.read_csv("training_data\\Held_Out_Configurations.csv");

#print(train.head());
#print(train.describe());

X_train = train[["ROB", "IssueWidth", "L1Size"]]; #features to train off of
X_test = test[["ROB", "IssueWidth", "L1Size"]]; #features to test against

#training target outputs to maximize/minimize
y_train = train["IPC"]; #train against this output parameter
y_test = test["IPC"]; #test input parameter

from sklearn.metrics import(
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import numpy as np

import matplotlib.pyplot as plt

from pathlib import Path

print("\nComparing 3 different surrogate models:\n");

print("NOTE: The comparison between 3 surrogate models is having the models predict the held-out configurations below without being trained on them:\n", test, sep='');

#model 1: Linear Regression
print("\nModel 1: Linear Regression:");
from sklearn.linear_model import LinearRegression
print("IPC Only:");
linear_model1 = LinearRegression();
linear_model1.fit(X_train, train["IPC"]); #train for IPC
y_linear_prediction1 = linear_model1.predict(X_test); #predict IPC
print("Predicted IPC: ", y_linear_prediction1);
print("Mean Absolute Error (MAE): ", mean_absolute_error(test["IPC"], y_linear_prediction1));
print("Root Mean Squared Error (RMSE): ", np.sqrt(mean_squared_error(test["IPC"], y_linear_prediction1)));
print("R2 (R squared): ", r2_score(test["IPC"], y_linear_prediction1));
plt.scatter(test["IPC"], y_linear_prediction1);
plt.xlabel("Actual IPC");
plt.ylabel("Predicted IPC");
plt.title("Figure 1. Model 1: Linear Regression: Predicted vs Actual IPC: ");
plt.plot([test["IPC"].min(), test["IPC"].max()],[y_linear_prediction1.min(), y_linear_prediction1.max()],'r--');
Path("figures\\").mkdir(parents=True, exist_ok=True)
plt.savefig("figures\\Linear_Regression_IPC.png");

print("L1 Misses Only:");
linear_model2 = LinearRegression();
linear_model2.fit(X_train, train["L1Misses"]); #train for L1 misses
y_linear_prediction2 = linear_model2.predict(X_test); #predict L1 misses
print("Predicted L1 Misses: ", y_linear_prediction2);
print("Mean Absolute Error (MAE): ", mean_absolute_error(test["L1Misses"], y_linear_prediction2));
print("Root Mean Squared Error (RMSE): ", np.sqrt(mean_squared_error(test["L1Misses"], y_linear_prediction2)));
print("R2 (R squared): ", r2_score(test["L1Misses"], y_linear_prediction2));
plt.clf();
plt.scatter(test["L1Misses"], y_linear_prediction2);
plt.xlabel("Actual L1 Misses");
plt.ylabel("Predicted L1 Misses");
plt.title("Figure 2. Model 1: Linear Regression: Predicted vs Actual L1 Misses: ");
plt.plot([test["L1Misses"].min(), test["L1Misses"].max()],[y_linear_prediction2.min(), y_linear_prediction2.max()],'r--');
plt.savefig("figures\\Linear_Regression_L1.png");

print("Total CPU Cycles Only:");
linear_model3 = LinearRegression();
linear_model3.fit(X_train, train["Cycles"]); #train for total cycles
y_linear_prediction3 = linear_model3.predict(X_test); #predict total cycles
print("Predicted Total Cycles: ", y_linear_prediction3);
print("Mean Absolute Error (MAE): ", mean_absolute_error(test["Cycles"], y_linear_prediction3));
print("Root Mean Squared Error (RMSE): ", np.sqrt(mean_squared_error(test["Cycles"], y_linear_prediction3)));
print("R2 (R squared): ", r2_score(test["Cycles"], y_linear_prediction3));
plt.clf();
plt.scatter(test["Cycles"], y_linear_prediction3);
plt.xlabel("Actual Total CPU Cycles");
plt.ylabel("Predicted Total CPU Cycles");
plt.title("Figure 3. Model 1: Linear Regression: Predicted vs Actual Total CPU Cycles: ");
plt.plot([test["Cycles"].min(), test["Cycles"].max()],[y_linear_prediction3.min(), y_linear_prediction3.max()],'r--');
plt.savefig("figures\\Linear_Regression_Cycles.png");

print("All 3 Output Metrics Trained: ");
linear_model4 = LinearRegression();
linear_model4.fit(X_train, train[["IPC", "L1Misses", "Cycles"]]); #train for all 3 outputs
y_linear_prediction4 = linear_model4.predict(X_test); #predict all 3 outputs
print("All 3 predicted: ", y_linear_prediction4);

#model 2: Decision Tree
print("\nModel 2: Decision Tree:");
from sklearn.tree import DecisionTreeRegressor
print("IPC Only:");
tree_model1 = DecisionTreeRegressor(random_state=0);
tree_model1.fit(X_train, train["IPC"]); #train for IPC
y_tree_prediction1 = tree_model1.predict(X_test); #predict IPC
print("Predicted IPC: ", y_tree_prediction1);
print("Mean Absolute Error (MAE): ", mean_absolute_error(test["IPC"], y_tree_prediction1));
print("Root Mean Squared Error (RMSE): ", np.sqrt(mean_squared_error(test["IPC"], y_tree_prediction1)));
print("R2 (R squared): ", r2_score(test["IPC"], y_tree_prediction1));
plt.clf();
plt.scatter(test["IPC"], y_tree_prediction1);
plt.xlabel("Actual IPC");
plt.ylabel("Predicted IPC");
plt.title("Figure 4. Model 2: Decision Tree: Predicted vs Actual IPC: ");
plt.plot([test["IPC"].min(), test["IPC"].max()],[y_tree_prediction1.min(), y_tree_prediction1.max()],'r--');
plt.savefig("figures\\Decision_Tree_IPC.png");

print("L1 Misses Only:");
tree_model2 = DecisionTreeRegressor(random_state=0);
tree_model2.fit(X_train, train["L1Misses"]); #train for L1 misses
y_tree_prediction2 = tree_model2.predict(X_test); #predict L1 misses
print("Predicted L1 Misses: ", y_tree_prediction2);
print("Mean Absolute Error (MAE): ", mean_absolute_error(test["L1Misses"], y_tree_prediction2));
print("Root Mean Squared Error (RMSE): ", np.sqrt(mean_squared_error(test["L1Misses"], y_tree_prediction2)));
print("R2 (R squared): ", r2_score(test["L1Misses"], y_tree_prediction2));
plt.clf();
plt.scatter(test["L1Misses"], y_tree_prediction2);
plt.xlabel("Actual L1 Misses");
plt.ylabel("Predicted L1 Misses");
plt.title("Figure 5. Model 2: Decision Tree: Predicted vs Actual L1 Misses: ");
plt.plot([test["L1Misses"].min(), test["L1Misses"].max()],[y_tree_prediction2.min(), y_tree_prediction2.max()],'r--');
plt.savefig("figures\\Decision_Tree_L1.png");

print("Total CPU Cycles Only:");
tree_model3 = DecisionTreeRegressor(random_state=0);
tree_model3.fit(X_train, train["Cycles"]); #train for total cycles
y_tree_prediction3 = tree_model3.predict(X_test); #predict total cycles
print("Predicted Total Cycles: ", y_tree_prediction3);
print("Mean Absolute Error (MAE): ", mean_absolute_error(test["Cycles"], y_tree_prediction3));
print("Root Mean Squared Error (RMSE): ", np.sqrt(mean_squared_error(test["Cycles"], y_tree_prediction3)));
print("R2 (R squared): ", r2_score(test["Cycles"], y_tree_prediction3));
plt.clf();
plt.scatter(test["Cycles"], y_tree_prediction3);
plt.xlabel("Actual Total CPU Cycles");
plt.ylabel("Predicted Total CPU Cycles");
plt.title("Figure 6. Model 2: Decision Tree: Predicted vs Actual Total CPU Cycles: ");
plt.plot([test["Cycles"].min(), test["Cycles"].max()],[y_tree_prediction3.min(), y_tree_prediction3.max()],'r--');
plt.savefig("figures\\Decision_Tree_Cycles.png");

print("All 3 Output Metrics Trained:");
tree_model4 = DecisionTreeRegressor(random_state=0);
tree_model4.fit(X_train, train[["IPC", "L1Misses", "Cycles"]]); #train for all 3 outputs
y_tree_prediction4 = tree_model4.predict(X_test); #predict for all 3 outputs
print("All 3 predicted: ", y_tree_prediction4);

#model 3: Random Forest
print("\nModel 3: Random Forest:");
from sklearn.ensemble import RandomForestRegressor
print("IPC Only:");
forest_model1 = RandomForestRegressor(
    n_estimators=100,
    random_state=0
);
forest_model1.fit(X_train, train["IPC"]); #train for IPC
y_forest_prediction1 = forest_model1.predict(X_test); #predict for IPC
print("Predicted IPC: ", y_forest_prediction1);
print("Mean Absolute Error (MAE): ", mean_absolute_error(test["IPC"], y_forest_prediction1));
print("Root Mean Squared Error (RMSE): ", np.sqrt(mean_squared_error(test["IPC"], y_forest_prediction1)));
print("R2 (R squared): ", r2_score(test["IPC"], y_forest_prediction1));
plt.clf();
plt.scatter(test["IPC"], y_forest_prediction1);
plt.xlabel("Actual IPC");
plt.ylabel("Predicted IPC");
plt.title("Figure 7. Model 3: Random Forest: Predicted vs Actual IPC: ");
plt.plot([test["IPC"].min(), test["IPC"].max()],[y_forest_prediction1.min(), y_forest_prediction1.max()],'r--');
plt.savefig("figures\\Random_Forest_IPC.png");

print("L1 Misses Only:");
forest_model2 = RandomForestRegressor(
    n_estimators=100,
    random_state=0
);
forest_model2.fit(X_train, train["L1Misses"]); #train for L1 misses
y_forest_prediction2 = forest_model2.predict(X_test); #predict for L1 misses
print("Predicted L1 Misses: ", y_forest_prediction2);
print("Mean Absolute Error (MAE): ", mean_absolute_error(test["L1Misses"], y_forest_prediction2));
print("Root Mean Squared Error (RMSE): ", np.sqrt(mean_squared_error(test["L1Misses"], y_forest_prediction2)));
print("R2 (R squared): ", r2_score(test["L1Misses"], y_forest_prediction2));
plt.clf();
plt.scatter(test["L1Misses"], y_forest_prediction2);
plt.xlabel("Actual L1 Misses");
plt.ylabel("Predicted L1 Misses");
plt.title("Figure 8. Model 3: Random Forest: Predicted vs Actual L1 Misses: ");
plt.plot([test["L1Misses"].min(), test["L1Misses"].max()],[y_forest_prediction2.min(), y_forest_prediction2.max()],'r--');
plt.savefig("figures\\Random_Forest_L1.png");

print("Total CPU Cycles Only:");
forest_model3 = RandomForestRegressor(
    n_estimators=100,
    random_state=0
);
forest_model3.fit(X_train, train["Cycles"]); #train for total cycles
y_forest_prediction3 = forest_model3.predict(X_test); #predict for total cycles
print("Predicted Total Cycles: ", y_forest_prediction3);
print("Mean Absolute Error (MAE): ", mean_absolute_error(test["Cycles"], y_forest_prediction3));
print("Root Mean Squared Error (RMSE): ", np.sqrt(mean_squared_error(test["Cycles"], y_forest_prediction3)));
print("R2 (R squared): ", r2_score(test["Cycles"], y_forest_prediction3));
plt.clf();
plt.scatter(test["Cycles"], y_forest_prediction3);
plt.xlabel("Actual Total CPU Cycles");
plt.ylabel("Predicted Total CPU Cycles");
plt.title("Figure 9. Model 3: Random Forest: Predicted vs Actual Total CPU Cycles: ");
plt.plot([test["Cycles"].min(), test["Cycles"].max()],[y_forest_prediction3.min(), y_forest_prediction3.max()],'r--');
plt.savefig("figures\\Random_Forest_Cycles.png");

print("All 3 Output Metrics Trained:");
forest_model4 = RandomForestRegressor(
    n_estimators=100,
    random_state=0
);
forest_model4.fit(X_train, train[["IPC", "L1Misses", "Cycles"]]); #train for all 3 outputs
y_forest_prediction4 = forest_model4.predict(X_test); #predict for all 3 outputs
print("All 3 predicted: ", y_forest_prediction4);

#tble1:
#ROWS = ["Linear Regression", "Decision Tree", "Random Forest"];
#COLUMNS = ["R2", "MAE", "RMSE"];
r2 = [r2_score(test["IPC"], y_linear_prediction1), r2_score(test["IPC"], y_tree_prediction1), r2_score(test["IPC"], y_forest_prediction1), r2_score(test["L1Misses"], y_linear_prediction2), r2_score(test["L1Misses"], y_tree_prediction2), r2_score(test["L1Misses"], y_forest_prediction2), r2_score(test["Cycles"], y_linear_prediction3), r2_score(test["Cycles"], y_tree_prediction3), r2_score(test["Cycles"], y_forest_prediction3)]
mae = [mean_absolute_error(test["IPC"], y_linear_prediction1), mean_absolute_error(test["IPC"], y_tree_prediction1), mean_absolute_error(test["IPC"], y_forest_prediction1), mean_absolute_error(test["L1Misses"], y_linear_prediction2), mean_absolute_error(test["L1Misses"], y_tree_prediction2), mean_absolute_error(test["L1Misses"], y_forest_prediction2), mean_absolute_error(test["Cycles"], y_linear_prediction3), mean_absolute_error(test["Cycles"], y_tree_prediction3), mean_absolute_error(test["Cycles"], y_forest_prediction3)]
rmse = [np.sqrt(mean_squared_error(test["IPC"], y_linear_prediction1)), np.sqrt(mean_squared_error(test["IPC"], y_tree_prediction1)), np.sqrt(mean_squared_error(test["IPC"], y_forest_prediction1)), np.sqrt(mean_squared_error(test["L1Misses"], y_linear_prediction2)), np.sqrt(mean_squared_error(test["L1Misses"], y_tree_prediction2)), np.sqrt(mean_squared_error(test["L1Misses"], y_forest_prediction2)), np.sqrt(mean_squared_error(test["Cycles"], y_linear_prediction3)), np.sqrt(mean_squared_error(test["Cycles"], y_tree_prediction3)), np.sqrt(mean_squared_error(test["Cycles"], y_forest_prediction3))]
diff = [((np.mean(y_linear_prediction1)-np.mean(test["IPC"]))/np.mean(test["IPC"]))*100, ((np.mean(y_tree_prediction1)-np.mean(test["IPC"]))/np.mean(test["IPC"]))*100, ((np.mean(y_forest_prediction1)-np.mean(test["IPC"]))/np.mean(test["IPC"]))*100, ((np.mean(y_linear_prediction2)-np.mean(test["L1Misses"]))/np.mean(test["L1Misses"]))*100, ((np.mean(y_tree_prediction2)-np.mean(test["L1Misses"]))/np.mean(test["L1Misses"]))*100, ((np.mean(y_forest_prediction2)-np.mean(test["L1Misses"]))/np.mean(test["L1Misses"]))*100, ((np.mean(y_linear_prediction3)-np.mean(test["Cycles"]))/np.mean(test["Cycles"]))*100, ((np.mean(y_tree_prediction3)-np.mean(test["Cycles"]))/np.mean(test["Cycles"]))*100, ((np.mean(y_forest_prediction3)-np.mean(test["Cycles"]))/np.mean(test["Cycles"]))*100]

tble1 = pd.DataFrame({"R2": r2, "MAE": mae, "RMSE": rmse, "%Diff": diff}, index=["Linear Regression(IPC)", "Decision Tree(IPC)", "Random Forest(IPC)", "Linear Regression(L1Misses)", "Decision Tree(L1Misses)", "Random Forest(L1Misses)", "Linear Regression(Cycles)", "Decision Tree(Cycles)", "Random Forest(Cycles)"], dtype=object);
print("\nTable 1: Precision & Accuracy By Model:\n", tble1, sep='');

#tble2:
#ROWS = ["Linear Regression", "Decision Tree", "Random Forest", "Simulation"];
#COLUMNS = ["IPC", "L1Misses", "Cycles"];
tble2 = pd.DataFrame({"IPC": [y_linear_prediction1, y_tree_prediction1, y_forest_prediction1, list(test["IPC"])], "L1Misses": [y_linear_prediction2, y_tree_prediction2, y_forest_prediction2, list(test["L1Misses"])], "Cycles": [y_linear_prediction3, y_tree_prediction3, y_forest_prediction3, list(test["Cycles"])]}, index=["Linear Regression", "Decision Tree", "Random Forest", "Simulation"], dtype=object);
print("\nTable 2: Direct Comparison of Values by Model:\n", tble2, sep='');

print("\nTable 3: Random Forest Feature Importance: ");
for name, importance in zip(
    X_train.columns,
    forest_model4.feature_importances_
):
    print(name, importance);
    
print("\nTable 3.1: Random Forest Feature Importance (IPC): ");
for name, importance in zip(
    X_train.columns,
    forest_model1.feature_importances_
):
    print(name, importance);
    
print("\nTable 3.2: Random Forest Feature Importance (L1 Misses): ");
for name, importance in zip(
    X_train.columns,
    forest_model2.feature_importances_
):
    print(name, importance);
    
print("\nTable 3.3: Random Forest Feature Importance (Cycles): ");
for name, importance in zip(
    X_train.columns,
    forest_model3.feature_importances_
):
    print(name, importance);

print("\nMachine Learning search predictions vs baseline search algorithms:");
#tree model?

#forest model (all 3)
candidates = [];
for rob in [64, 96, 128, 192, 256]:
    for issue in [2, 4, 6, 8]:
        for l1 in [8192, 16384, 32768, 65536, 131072]:
            candidates.append([rob, issue, l1]);

options = pd.DataFrame(candidates, columns=["ROB", "IssueWidth", "L1Size"], dtype=object);
predicted_metrics = pd.DataFrame(forest_model4.predict(options), columns=["IPC", "L1Misses", "Cycles"]);
options["IPC"] = predicted_metrics["IPC"];
options["L1Misses"] = predicted_metrics["L1Misses"];
options["Cycles"] = predicted_metrics["Cycles"];

highest_ipc = options.loc[options["IPC"].idxmax()];
print("Random Forest: Highest Predicted IPC Config:\n", highest_ipc, sep='');

lowest_l1_misses = options.loc[options["L1Misses"].idxmin()];
print("Random Forest: Lowest Predicted L1 Misses Config:\n", lowest_l1_misses, sep='');

lowest_cycles = options.loc[options["Cycles"].idxmin()];
print("Random Forest: Lowest Predicted Total CPU Cycles Config:\n", lowest_cycles, sep='');

#this dataset is for baselines, uses all 39 configuration runs to compare the AI suggestions to
all_data = pd.concat([train, test], ignore_index=True);
#baseline: random search (for each of the 3)
best_random1 = [];
best_random2 = [];
best_random3 = [];
best_random_ipc = [];
best_random_misses = [];
best_random_cycles = [];
runs = 100;
for i in range(runs):
    sample = pd.DataFrame(all_data.sample(n=5), columns=["ROB", "IssueWidth", "L1Size", "IPC", "L1Misses", "Cycles"], dtype=object);
    best_random1.append(sample.loc[sample["IPC"].idxmax()]);
    best_random_ipc.append(sample["IPC"].max());
    best_random2.append(sample.loc[sample["L1Misses"].idxmin()]);
    best_random_misses.append(sample["L1Misses"].min());
    best_random3.append(sample.loc[sample["Cycles"].idxmin()]);
    best_random_cycles.append(sample["Cycles"].min());

base1 = pd.DataFrame(best_random1, columns=["ROB", "IssueWidth", "L1Size", "IPC", "L1Misses", "Cycles"], dtype=object).drop_duplicates();
rand_ipc_config = base1.loc[base1["IPC"].idxmax()]
print("Baseline: Random Search: Highest IPC Config:\n", rand_ipc_config, sep='');
print("Baseline: Random Search: Average Highest IPC after ", runs, " runs: ", np.mean(best_random_ipc), sep='');

base2 = pd.DataFrame(best_random2, columns=["ROB", "IssueWidth", "L1Size", "IPC", "L1Misses", "Cycles"], dtype=object).drop_duplicates();
rand_misses_config = base2.loc[base2["L1Misses"].idxmin()];
print("Baseline: Random Search: Lowest L1 Misses Config:\n", rand_misses_config, sep='');
print("Baseline: Random Search: Average Lowest L1 Misses after ", runs, " runs: ", np.mean(best_random_misses), sep='');

base3 = pd.DataFrame(best_random3, columns=["ROB", "IssueWidth", "L1Size", "IPC", "L1Misses", "Cycles"], dtype=object).drop_duplicates();
rand_cycles_config = base3.loc[base3["Cycles"].idxmin()];
print("Baseline: Random Search: Lowest Total CPU Cycles Config:\n", rand_cycles_config, sep='');
print("Baseline: Random Search: Average Lowest Total CPU Cycles after ", runs, " runs: ", np.mean(best_random_cycles), sep='');

#ground truth baseline: grid search (for each of the 3)
#pd.DataFrame(train, columns=["ROB", "IssueWidth", "L1Size", "IPC", "L1Misses", "Cycles"], dtype=object);
max_ipc = all_data.iloc[all_data["IPC"].idxmax()].astype(object);
print("Ground Truth Baseline: Grid Search: Highest IPC Configuration:\n", max_ipc, sep='');
min_misses = all_data.iloc[all_data["L1Misses"].idxmin()].astype(object);
print("Ground Truth Baseline: Grid Search: Lowest L1 Misses Configuration:\n", min_misses, sep='');
min_cycles = all_data.iloc[all_data["Cycles"].idxmin()].astype(object);
print("Ground Truth Baseline: Grid Search: Lowest Total CPU Cycles Configuration:\n", min_cycles, sep='');

#compare accuracies (compare Random Forest against baseline ground truth)
# best_ipc_comparison = pd.DataFrame(highest_ipc, rand_ipc_config, max_ipc, ((highest_ipc-rand_ipc_config)/rand_ipc_config)*100.0, ((highest_ipc-max_ipc)/max_ipc)*100.0, columns=["Random Forest", "Random Search(baseline1)", "Grid Search(baseline2)", "%difference baseline1", "%difference baseline2"], index=["ROB", "IssueWidth", "L1Size", "IPC", "L1Misses", "Cycles"], dtype=object);
# 
# best_misses_comparison = pd.DataFrame(lowest_l1_misses, rand_misses_config, min_misses, ((lowest_l1_misses-rand_misses_config)/rand_misses_config)*100.0, ((lowest_l1_misses-min_misses)/min_misses)*100.0, columns=["Random Forest", "Random Search(baseline1)", "Grid Search(baseline2)", "%difference baseline1", "%difference baseline2"], index=["ROB", "IssueWidth", "L1Size", "IPC", "L1Misses", "Cycles"], dtype=object);
# 
# best_cycles_comparison = pd.DataFrame(lowest_cycles, rand_cycles_config, min_cycles, ((lowest_cycles-rand_cycles_config)/rand_cycles_config)*100.0, ((lowest_cycles-min_cycles)/min_cycles)*100.0, columns=["Random Forest", "Random Search(baseline1)", "Grid Search(baseline2)", "%difference baseline1", "%difference baseline2"], index=["ROB", "IssueWidth", "L1Size", "IPC", "L1Misses", "Cycles"], dtype=object);
pd.set_option('display.max_rows', None);
pd.set_option('display.max_columns', None);
pd.set_option('display.width', None);
pd.set_option('display.max_colwidth', None);

best_ipc_comparison = pd.DataFrame({"Random Forest": highest_ipc, "Random Search(baseline1)": rand_ipc_config, "Grid Search(baseline2)": max_ipc, "%Diff Baseline1": ((highest_ipc-rand_ipc_config)/rand_ipc_config)*100.0, "%Diff Baseline2": ((highest_ipc-max_ipc)/max_ipc)*100.0}, index=["ROB", "IssueWidth", "L1Size", "IPC", "L1Misses", "Cycles"], dtype=object);
print("\nTable 4: Best IPC: Comparing Random Forest Model Suggestions to both baselines:\n", best_ipc_comparison, sep='');
best_misses_comparison = pd.DataFrame({"Random Forest": lowest_l1_misses, "Random Search(baseline1)": rand_misses_config, "Grid Search(baseline2)": min_misses, "%Diff Baseline1": ((lowest_l1_misses-rand_misses_config)/rand_misses_config)*100.0, "%Diff Baseline2": ((lowest_l1_misses-min_misses)/min_misses)*100.0}, index=["ROB", "IssueWidth", "L1Size", "IPC", "L1Misses", "Cycles"], dtype=object);
print("\nTable 5: Lowest L1 Misses: Comparing Random Forest Model Suggestions to both baselines:\n", best_misses_comparison, sep='');
best_cycles_comparison = pd.DataFrame({"Random Forest": lowest_cycles, "Random Search(baseline1)": rand_cycles_config, "Grid Search(baseline2)": min_cycles, "%Diff Baseline1": ((lowest_cycles-rand_cycles_config)/rand_cycles_config)*100.0, "%Diff Baseline2": ((lowest_cycles-min_cycles)/min_cycles)*100.0}, index=["ROB", "IssueWidth", "L1Size", "IPC", "L1Misses", "Cycles"], dtype=object);
print("\nTable 6: Lowest Total Number of CPU Cycles: Comparing Random Forest Model Suggestions to both baselines:\n", best_cycles_comparison, sep='');

#compare with actual runs