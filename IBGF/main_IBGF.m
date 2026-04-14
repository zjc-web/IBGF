
clear; clc; close all;
    rng(4324); 
    
    result_folder = 'result';
    if ~exist(result_folder, 'dir'), mkdir(result_folder); end
    
    data_folder = 'data';
    file_list = dir(fullfile(data_folder, '*.mat'));
    knn_list = [5]; 
    order_list = [15]; 
    
    for f = 1:length(file_list)
        data_name = file_list(f).name;
        fprintf('\n================================\n', ...
            data_name, f, length(file_list));
            
        data_path = fullfile(data_folder, data_name);
        S = load(data_path);
        
        
        if isfield(S, 'X')
            if iscell(S.X), X_cell = S.X; else, X_cell = {S.X}; end
        else
             continue;
        end
        if isfield(S, 'Y'), gt = double(full(S.Y));
        else,  continue;
        end
        if size(gt,1) < size(gt,2), gt = gt'; end
        
        num_views = length(X_cell);
        n = size(X_cell{1}, 1);
        c = length(unique(gt));
        
       
        for v = 1:num_views
            X_tmp = double(full(X_cell{v}));
            X_tmp = (X_tmp - min(X_tmp(:))) ./ (max(X_tmp(:)) - min(X_tmp(:)) + eps);
            X_cell{v} = X_tmp;
        end      
        params.knn_list = knn_list;
        params.order_list = order_list;
        
    
        tic; 
        full_results = run_mkgfc_experiment(X_cell, gt, params);
        run_time = toc;
        fprintf(' %s time: %.4f s\n', data_name, run_time);
       
        
        if ~isempty(full_results)
            file_save_name = ['Results_', data_name];
            full_save_path = fullfile(result_folder, file_save_name);
           
            save(full_save_path, 'full_results', 'X_cell', 'gt', 'run_time');
        end
    end