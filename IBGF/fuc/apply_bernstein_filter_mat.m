function out_mat = apply_bernstein_filter_mat(in_mat, L_scaled, alpha_v, order)
    [n, ncols] = size(in_mat);
    num_k = order + 1;
    beta = cell(num_k, 1);
    for j = 1:num_k
        beta{j} = alpha_v(j) * in_mat; 
    end
    I_minus_L = speye(n) - L_scaled;
    for k = 1:order
        for j = 1:(order - k + 1)
            beta{j} = I_minus_L * beta{j} + L_scaled * beta{j+1};
        end
    end
    out_mat = beta{1};
end