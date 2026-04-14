function [H, alpha, obj_history] = solve_adaptive_bernstein(L_scaled_cell, c, order, max_iter)
    num_views = length(L_scaled_cell);
    n = size(L_scaled_cell{1}, 1);
    L_avg = L_scaled_cell{1};
    for v = 2:num_views
        L_avg = L_avg + L_scaled_cell{v};
    end
    L_avg = L_avg / num_views;
    [H, ~] = eigs(speye(n) - L_avg, c, 'la');
   %H = orth(rand(n, c));
    alpha_list = cell(num_views, 1);
    for v = 1:num_views
        alpha_v = ones(order + 1, 1);
        alpha_list{v} = alpha_v / norm(alpha_v);
    end
    obj_history = [];
    
    for iter = 1:max_iter
      %  
       for sub_iter = 1   
            S_total_H = zeros(n, c);
            for v = 1:num_views
                GvH = apply_bernstein_filter_mat(H, L_scaled_cell{v}, alpha_list{v}, order);
                S_total_H = S_total_H + apply_bernstein_filter_mat(GvH, L_scaled_cell{v}, alpha_list{v}, order);
            end
            
            [U, ~, V] = svd(S_total_H, 'econ');
            H = U * V'; 
        end

       %
        current_obj_val = 0;
        for v = 1:num_views
            Responses = get_all_bernstein_bases_on_H(H, L_scaled_cell{v}, order);
            num_k = order + 1;
            Q_v = zeros(num_k, num_k);
            for i = 1:num_k
                for j = i:num_k
                    val = sum(sum(Responses{i} .* Responses{j})); 
                    Q_v(i, j) = val;
                    Q_v(j, i) = val;
                end
            end
            Q_v = (Q_v + Q_v') / 2;
            
            [V_q, D_q] = eig(Q_v);
            [~, max_idx] = max(diag(D_q));
            alpha_new = V_q(:, max_idx);
            alpha_list{v} = alpha_new / (norm(alpha_new) + eps);
            current_obj_val = current_obj_val + alpha_new' * Q_v * alpha_new;
        end
        
        obj_history = [obj_history; current_obj_val];
        if iter > 1 && abs(obj_history(end) - obj_history(end-1)) / (abs(obj_history(end-1)) + eps) < 1e-5
            break;
        end
    end
    alpha = cell2mat(alpha_list);
end
