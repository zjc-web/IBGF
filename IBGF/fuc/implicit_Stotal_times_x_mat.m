function y = implicit_Stotal_times_x_mat(x, L_scaled_cell, alpha_list, order)
    V = length(L_scaled_cell);
    y = zeros(size(x));
    for v = 1:V
        Gx = apply_bernstein_filter_mat(x, L_scaled_cell{v}, alpha_list{v}, order);
        y = y + apply_bernstein_filter_mat(Gx, L_scaled_cell{v}, alpha_list{v}, order);
    end
end