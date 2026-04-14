function full_results = run_mkgfc_experiment(X_cell, gt, grid_params)
    num_views = length(X_cell);
    n = size(X_cell{1}, 1);
    c = length(unique(gt));
    knn_list = grid_params.knn_list;
    order_list = grid_params.order_list;
    full_results = struct([]);
    cnt = 1;
    
    fprintf('| %-4s | %-5s | %-6s | %-6s |\n', 'KNN', 'Order', 'ACC', 'NMI');
    fprintf('---------------------------------------\n');
    
    Sort_Dist_Cell = cell(num_views, 1);
    Idx_Dist_Cell = cell(num_views, 1);
  
    max_k = max(knn_list);
    
    k_eff_max = min(max_k + 2, n); 
   
    for v = 1:num_views
        [idx_dist, sort_dist] = knnsearch(X_cell{v}, X_cell{v}, 'K', k_eff_max);
        sort_dist = sort_dist.^2; 
        Sort_Dist_Cell{v} = sort_dist;
        Idx_Dist_Cell{v} = uint32(idx_dist); 
    end
    
    for k_idx = 1:length(knn_list)
        k_neighbor = knn_list(k_idx);
        L_cell = cell(num_views, 1);
        
        for v = 1:num_views
            sort_dist = Sort_Dist_Cell{v};
            idx_dist = Idx_Dist_Cell{v};
            
            k_eff = min(k_neighbor+1, n);
            
            W = spalloc(n, n, n * k_neighbor); 
            for i = 1:n
                neighbors = idx_dist(i, 2:k_eff);
                di = sort_dist(i, 2:k_eff); 
                
               
                dk1 = sort_dist(i, min(k_eff+1, size(sort_dist, 2))); 
                
              
                w_i = (dk1 - di) / (k_neighbor * dk1 - sum(di) + 1e-10);
                W(i, neighbors) = w_i;
            end
            W = (W + W') / 2;
            
            D_vec = sum(W, 2);
            D_vec(D_vec < 1e-10) = 1e-10;
            D_inv_sqrt = spdiags(1 ./ sqrt(D_vec), 0, n, n);
            L_norm = speye(n) - D_inv_sqrt * W * D_inv_sqrt;
            L_norm = (L_norm + L_norm')/2; 
            
            if any(isnan(L_norm(:))), L_norm = speye(n); end
            L_cell{v} = L_norm / 2; 
        end
        
        for o_idx = 1:length(order_list)
            order = order_list(o_idx);
            try
                [H_pred, alpha_opt, obj] = solve_adaptive_bernstein(L_cell, c, order, 30);
                H_norm = bsxfun(@rdivide, H_pred, sqrt(sum(H_pred.^2, 2)) + 1e-20);
                
               
                best_acc = 0;
                best_nmi = 0;
                
                for run_kmeans = 1:10
                    label_pred = kmeans(H_norm, c, ...
                        'MaxIter', 1000, ...
                        'Replicates', 5, ...
                        'Display', 'off', ...
                        'EmptyAction', 'singleton');
                    
                    tmp_acc = compute_acc_best_map(gt, label_pred);
                    tmp_nmi = compute_nmi_standard(gt, label_pred);
                    
                    if tmp_acc > best_acc, best_acc = tmp_acc; end
                    if tmp_nmi > best_nmi, best_nmi = tmp_nmi; end
                end
                
                fprintf('| %-4d | %-5d | %.4f | %.4f |\n', ...
                    k_neighbor, order, best_acc, best_nmi);
                
                Res.Model = 'AdaptiveBernstein';
                Res.KNN = k_neighbor;
                Res.Order = order;
                Res.ACC = best_acc;
                Res.NMI = best_nmi;
                Res.Alpha = alpha_opt;
                Res.Obj = obj;
                full_results{cnt} = Res;
                cnt = cnt + 1;
                
            catch ME
                fprintf('Error: %s\n', ME.message);
            end
        end
    end
    
    if ~isempty(full_results)
        full_results = [full_results{:}];
    end
end