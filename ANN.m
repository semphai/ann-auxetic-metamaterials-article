%% ANN for Auxetic Metamaterial Property Prediction
% Architecture: 11-5-2 (11 inputs, 5 hidden, 2 outputs)
% Training algorithm: Bayesian regularization (trainbr)
% Multi-seed training for robustness

clear; clc; close all;

%% 1. Load Dataset
% Assuming CSV file with 11 inputs (columns 1-11) and 2 outputs (columns 12-13)
data = readmatrix('training_data.csv'); % Replace with actual file name
inputs_raw = data(:, 1:11)';   % 11 x 192 matrix
targets_raw = data(:, 12:13)'; % 2 x 192 matrix

%% 2. Train-Test Split (80:20)
rng(42); % For reproducibility
n_samples = size(inputs_raw, 2);
idx = randperm(n_samples);
train_idx = idx(1:round(0.8*n_samples));
test_idx = idx(round(0.8*n_samples)+1:end);

inputs_train = inputs_raw(:, train_idx);
inputs_test = inputs_raw(:, test_idx);
targets_train = targets_raw(:, train_idx);
targets_test = targets_raw(:, test_idx);

%% 3. Robust Normalization (Using median and MAD)
% Input normalization
med_in = median(inputs_train, 2);
mad_in = mad(inputs_train, 1, 2); % Median absolute deviation
inputs_train_norm = (inputs_train - med_in) ./ (1.4826 * mad_in);
inputs_test_norm = (inputs_test - med_in) ./ (1.4826 * mad_in);

% Output normalization (for Elastic Modulus - may need transformation)
med_out = median(targets_train, 2);
mad_out = mad(targets_train, 1, 2);
targets_train_norm = (targets_train - med_out) ./ (1.4826 * mad_out);
targets_test_norm = (targets_test - med_out) ./ (1.4826 * mad_out);

%% 4. Multi-Seed Training
seeds = [42, 123, 456, 789, 999];
n_seeds = length(seeds);
train_rmse = zeros(n_seeds, 2);
test_rmse = zeros(n_seeds, 2);
train_r2 = zeros(n_seeds, 2);
test_r2 = zeros(n_seeds, 2);
networks = cell(n_seeds, 1);

for s = 1:n_seeds
    rng(seeds(s));
    
    % Create feedforward network: 11 inputs, 5 hidden, 2 outputs
    net = feedforwardnet(5, 'trainbr');
    
    % Set activation functions
    net.layers{1}.transferFcn = 'tansig';  % Hidden layer: tan-sigmoid
    net.layers{2}.transferFcn = 'purelin'; % Output layer: linear
    
    % Training parameters
    net.trainParam.epochs = 1000;
    net.trainParam.min_grad = 1e-10;
    net.trainParam.mu = 0.005;
    net.trainParam.mu_dec = 0.1;
    net.trainParam.mu_inc = 10;
    net.trainParam.mu_max = 1e10;
    net.divideFcn = 'dividerand';
    net.divideParam.trainRatio = 1.0;  % No validation set (use regularization)
    net.divideParam.valRatio = 0;
    net.divideParam.testRatio = 0;
    
    % Train the network
    [net, tr] = train(net, inputs_train_norm, targets_train_norm);
    networks{s} = net;
    
    % Predictions
    train_pred_norm = net(inputs_train_norm);
    test_pred_norm = net(inputs_test_norm);
    
    % Denormalize predictions
    train_pred = train_pred_norm .* (1.4826 * mad_out) + med_out;
    test_pred = test_pred_norm .* (1.4826 * mad_out) + med_out;
    
    % Performance metrics
    for i = 1:2 % 1: Poisson's ratio, 2: Elastic Modulus
        train_rmse(s, i) = sqrt(mean((targets_train(i,:) - train_pred(i,:)).^2));
        test_rmse(s, i) = sqrt(mean((targets_test(i,:) - test_pred(i,:)).^2));
        
        ss_res_train = sum((targets_train(i,:) - train_pred(i,:)).^2);
        ss_tot_train = sum((targets_train(i,:) - mean(targets_train(i,:))).^2);
        train_r2(s, i) = 1 - ss_res_train / ss_tot_train;
        
        ss_res_test = sum((targets_test(i,:) - test_pred(i,:)).^2);
        ss_tot_test = sum((targets_test(i,:) - mean(targets_test(i,:))).^2);
        test_r2(s, i) = 1 - ss_res_test / ss_tot_test;
    end
end

%% 5. Display Results
fprintf('\n========== RESULTS ==========\n');
fprintf('Poisson''s Ratio (ν):\n');
fprintf('  Best Test R²: %.4f (Seed %d)\n', max(test_r2(:,1)), seeds(test_r2(:,1) == max(test_r2(:,1))));
fprintf('  Mean Test R²: %.4f ± %.4f\n', mean(test_r2(:,1)), std(test_r2(:,1)));

fprintf('\nElastic Modulus (E):\n');
fprintf('  Best Test R²: %.4f (Seed %d)\n', max(test_r2(:,2)), seeds(test_r2(:,2) == max(test_r2(:,2))));
fprintf('  Mean Test R²: %.4f ± %.4f\n', mean(test_r2(:,2)), std(test_r2(:,2)));

%% 6. Save Best Model (Seed 123)
best_seed_idx = find(seeds == 123);
best_net = networks{best_seed_idx};
save('best_ANN_model.mat', 'best_net', 'med_in', 'mad_in', 'med_out', 'mad_out');

%% 7. Function to Make Predictions on New Data
function pred = predict_ann(model_file, new_inputs)
    % Load saved model
    load(model_file, 'best_net', 'med_in', 'mad_in', 'med_out', 'mad_out');
    
    % Normalize inputs
    new_inputs_norm = (new_inputs - med_in) ./ (1.4826 * mad_in);
    
    % Predict (normalized)
    pred_norm = best_net(new_inputs_norm);
    
    % Denormalize outputs
    pred = pred_norm .* (1.4826 * mad_out) + med_out;
end