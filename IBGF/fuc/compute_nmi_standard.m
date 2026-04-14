function nmi = compute_nmi_standard(x, y)
    n = length(x);
    [~,~,x] = unique(x);
    [~,~,y] = unique(y);
    
    Hx = 0;
    for i=1:max(x)
        p=sum(x==i)/n;
        if p>0, Hx=Hx-p*log2(p); end
    end
    
    Hy = 0;
    for i=1:max(y)
        p=sum(y==i)/n;
        if p>0, Hy=Hy-p*log2(p); end
    end
    
    MI = 0;
    for i=1:max(x)
        for j=1:max(y)
            p_xy = sum(x==i & y==j)/n;
            p_x = sum(x==i)/n;
            p_y = sum(y==j)/n;
            if p_xy > 0
                MI = MI + p_xy*log2(p_xy/(p_x*p_y));
            end
        end
    end
    nmi = 2*MI/(Hx+Hy+eps);
end