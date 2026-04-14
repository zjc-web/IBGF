function acc = compute_acc_best_map(y_true, y_pred)
    y_true = y_true(:);
    y_pred = y_pred(:);
    n = length(y_true);
    u_true = unique(y_true);
    u_pred = unique(y_pred);
    n_class = max(length(u_true), length(u_pred));
    
    G = zeros(n_class, n_class);
    for i = 1:n_class
        idx_true = (y_true == i);
        for j = 1:n_class
            idx_pred = (y_pred == j);
            G(i, j) = sum(idx_true & idx_pred);
        end
    end
    
    
    try
        [assignment, ~] = matchpairs(max(G(:)) - G, 1000);
    catch
        
       
    end
    
    total_correct = 0;
    for k = 1:size(assignment, 1)
        row = assignment(k, 1);
        col = assignment(k, 2);
        total_correct = total_correct + G(row, col);
    end
    acc = total_correct / n;
end