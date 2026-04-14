function Responses = get_all_bernstein_bases_on_H(H, L_scaled, order)
    num_k = order + 1;
    Responses = cell(num_k, 1);
    for k = 0:order
        temp_alpha = zeros(num_k, 1);
        temp_alpha(k+1) = 1;
        Responses{k+1} = apply_bernstein_filter_mat(H, L_scaled, temp_alpha, order);
    end
end