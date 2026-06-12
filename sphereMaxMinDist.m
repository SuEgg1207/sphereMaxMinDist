function [points, minDist] = sphereMaxMinDist(m, varargin)
% 在单位球面上最大化m个点之间的最小距离
%   [points, minDist] = sphereMaxMinDist(m)
%   [points, minDist] = sphereMaxMinDist(m, 'NumRestarts', 50, 'MaxIter', 1500, 'Verbose', true)

%  一些标记
%       m            - 点的数量 (m >= 2)
%       'NumRestarts' - 随机重启次数 (默认: 自适应, 8~150)
%       'MaxIter'     - 每次优化的最大迭代步数 (默认: 1500)
%       'Verbose'     - 是否显示进度
%       'Tol'         - 收敛容差 (默认: 1e-6)
%
%   输出:
%       points  - m×3 矩阵，每行是单位球面上的一个点
%       minDist - 任意两点之间的最小欧氏距离

    % ======================== 输入解析 ========================
    p = inputParser;
    p.addRequired('m', @(x) isnumeric(x) && isscalar(x) && x >= 2 && x == round(x));
    p.addParameter('NumRestarts', [], @(x) isnumeric(x) && isscalar(x) && x > 0);
    p.addParameter('MaxIter', 1200, @(x) isnumeric(x) && isscalar(x) && x > 0);
    p.addParameter('Verbose', false, @islogical);
    p.addParameter('Tol', 1e-6, @(x) isnumeric(x) && isscalar(x) && x > 0);
    p.parse(m, varargin{:});

    opts = p.Results;
    m = double(m);

    % 自适应重启次数
    if isempty(opts.NumRestarts)
        opts.NumRestarts = max(8, min(150, round(200 / sqrt(m))));
    end

    % ======================== 查表：已知精确解 ========================
    [points, minDist, found] = getKnownSolution(m);
    if found
        if opts.Verbose
            fprintf('使用已知精确解 (m = %d), minDist = %.8f\n', m, minDist);
        end
        return;
    end

    % ======================== 多起点优化 ========================
    bestPoints = [];
    bestMinDist = 0;

    if opts.Verbose
        fprintf('开始优化 m = %d (重启 %d 次)...\n', m, opts.NumRestarts);
    end

    for r = 1:opts.NumRestarts
        % 随机初始化：高斯采样 → 归一化（球面均匀分布）
        pts = randn(m, 3);
        pts = pts ./ vecnorm(pts, 2, 2);

        % 三阶段优化（新增：动量 + 模拟退火 + Adam + basin-hopping）
        [pts, finalDist] = threePhaseOptimize(pts, opts.MaxIter, opts.Tol);

        % 追踪最优结果
        if finalDist > bestMinDist
            bestMinDist = finalDist;
            bestPoints = pts;
        end

        if opts.Verbose && mod(r, max(1, floor(opts.NumRestarts/10))) == 0
            fprintf('  重启 %3d/%d, 当前最优 minDist = %.8f\n', r, opts.NumRestarts, bestMinDist);
        end
    end

    points = bestPoints;
    minDist = bestMinDist;

    if opts.Verbose
        fprintf('优化完成. 最终 minDist = %.8f\n', minDist);
    end
end

% ======================================================================
function [points, minDist] = threePhaseOptimize(points, maxIter, tol)
%   三阶段梯度优化

    m = size(points, 1);
    if m <= 1
        minDist = 0;
        return;
    end

    % ==================== 阶段1: 静电斥力 + 动量 + 模拟退火 ====================
    T0 = 0.02;         % 初始温度（噪声幅度）
    momentum = 0.85;   % 动量系数（高动量利于穿过浅局部极值）
    velocity = zeros(m, 3);

    nIter1 = 150;  % 动量加速后所需迭代更少
    for iter = 1:nIter1
        T = T0 * (0.95^iter);  % 温度
        [points, velocity, maxGrad] = electrostaticStep(points, velocity, 0.05, T, momentum);
        if maxGrad < tol && T < 1e-5
            break;
        end
    end

    % ==================== 阶段2: 最近点对聚焦优化 ====================
    alphaList = [5, 10, 20, 50];

    % Adam 状态变量
    adam_m = zeros(m, 3);   % 一阶矩估计（动量方向）
    adam_v = zeros(m, 3);   % 二阶矩估计（自适应步长）
    adam_t = 0;              % 时间步计数器

    nIter2 = floor(maxIter / length(alphaList));  % 300 per alpha
    for aIdx = 1:length(alphaList)
        alpha = alphaList(aIdx);
        step = 0.5 / alpha;  % 基础步长，Adam内部自适应调节

        for iter = 1:nIter2
            [points, adam_m, adam_v, adam_t, maxGrad] = ...
                smoothedMinStepAdam(points, adam_m, adam_v, adam_t, alpha, step);
            if maxGrad < tol
                break;
            end
        end
    end

    % ==================== 阶段3: Basin-hopping 扰动再优化 ====================
    bestPoints = points;
    bestDist = minPairwiseDist(points);

    nHops = max(1, min(3, round(12 / sqrt(m))));  % 自适应hop次数
    for hop = 1:nHops
        % 随机扰动约25%的点，帮助跳出当前局部极值
        perturbed = bestPoints;
        nPerturb = max(2, round(m * 0.25));
        idx = randperm(m, nPerturb);
        perturbed(idx, :) = perturbed(idx, :) + 0.08 * randn(nPerturb, 3);
        perturbed = perturbed ./ vecnorm(perturbed, 2, 2);

        % 快速静电再平衡（无退火）
        v = zeros(m, 3);
        for iter = 1:40
            [perturbed, v, ~] = electrostaticStep(perturbed, v, 0.03, 0, 0.85);
        end

        % Adam 精细优化
        am = zeros(m, 3);
        av = zeros(m, 3);
        at = 0;
        for iter = 1:60
            [perturbed, am, av, at, ~] = ...
                smoothedMinStepAdam(perturbed, am, av, at, 20, 0.025);
        end

        newDist = minPairwiseDist(perturbed);
        if newDist > bestDist
            bestPoints = perturbed;
            bestDist = newDist;
        end
    end

    points = bestPoints;
    minDist = bestDist;
end

% ======================================================================
function [points, velocity, maxGrad] = electrostaticStep(points, velocity, step, temperature, momentum)
%   静电斥力步
%   动量加速收敛；退火噪声帮助跳出局部极值

    m = size(points, 1);
    F = zeros(m, 3);

    for k = 1:m
        diff = points(k, :) - points;         % m×3
        dist = vecnorm(diff, 2, 2);           % m×1
        dist(k) = inf;                         % 排除自身
        f_k = sum(diff ./ (dist.^3), 1);      % 1×3: 力正比于1/r²

        % 投影到切平面：去掉径向分量
        normal = points(k, :);
        f_tangent = f_k - dot(f_k, normal) * normal;
        F(k, :) = f_tangent;
    end

    % 动量更新：历史梯度加权，加速收敛、平滑振荡
    velocity = momentum * velocity + step * F;

    % 模拟退火噪声：在切平面内添加随机扰动
    if temperature > 0
        noise = temperature * randn(m, 3);
        for k = 1:m
            n_k = points(k, :);
            noise(k, :) = noise(k, :) - dot(noise(k, :), n_k) * n_k;
        end
        velocity = velocity + noise;
    end

    % 更新位置并归一化回球面
    points = points + velocity;
    points = points ./ vecnorm(points, 2, 2);

    maxGrad = max(vecnorm(F, 2, 2));
end

% ======================================================================
function [points, adam_m, adam_v, adam_t, maxGrad] = smoothedMinStepAdam(points, adam_m, adam_v, adam_t, alpha, step)
%   最近点对聚焦优化

    m = size(points, 1);

    % 计算成对距离矩阵
    D = zeros(m, m);
    for i = 1:m
        D(i, :) = vecnorm(points(i, :) - points, 2, 2);
    end

    % 计算未归一化权重和归一化因子（仅上三角）
    upperMask = triu(true(m), 1);
    upperDists = D(upperMask);
    weights_unnorm = exp(-alpha * upperDists);
    weightSum = sum(weights_unnorm);

    if weightSum < 1e-300
        % 数值下溢保护：权重退化到最小值
        [~, idx] = min(upperDists);
        weights = zeros(size(upperDists));
        weights(idx) = 1;
    else
        weights = weights_unnorm / weightSum;
    end

    % 重构对称权重矩阵
    W = zeros(m, m);
    W(upperMask) = weights;
    W = W + W';  % 对称化

    % 计算梯度
    F = zeros(m, 3);
    for k = 1:m
        grad_k = zeros(1, 3);
        for j = 1:m
            if j == k || D(k, j) < 1e-12
                continue;
            end
            % (p_k - p_j) / d_kj  方向: 从j指向k（增大距离的方向）
            grad_k = grad_k + W(k, j) * (points(k, :) - points(j, :)) / D(k, j);
        end
        % 投影到切平面
        normal = points(k, :);
        F(k, :) = grad_k - dot(grad_k, normal) * normal;
    end

    % ==================== Adam ====================
    beta1 = 0.9;       % 一阶矩衰减率
    beta2 = 0.999;     % 二阶矩衰减率
    eps_adam = 1e-8;   % 数值稳定
    adam_t = adam_t + 1;

    % 指数滑动平均
    adam_m = beta1 * adam_m + (1 - beta1) * F;
    adam_v = beta2 * adam_v + (1 - beta2) * (F .^ 2);

    % 偏差校正（消除零初始化偏差）
    m_hat = adam_m / (1 - beta1^adam_t);
    v_hat = adam_v / (1 - beta2^adam_t);

    % Adam 更新：自适应步长 = step / (√(v_hat) + ε)
    update = step * m_hat ./ (sqrt(v_hat) + eps_adam);

    % 应用更新并归一化回球面
    points = points + update;
    points = points ./ vecnorm(points, 2, 2);

    maxGrad = max(vecnorm(F, 2, 2));
end

% ======================================================================
function d = minPairwiseDist(points)
%   计算成对最小欧氏距离（上三角优化，O(m²)）
    m = size(points, 1);
    if m < 2
        d = 0;
        return;
    end

    minD = inf;
    for i = 1:m-1
        diff = points(i, :) - points(i+1:m, :);
        dists = vecnorm(diff, 2, 2);
        minD = min(minD, min(dists));
    end
    d = minD;
end

% ======================================================================
function [points, minDist, found] = getKnownSolution(m)
%   返回已知精确球面构型
%   数据来源: N.J.A. Sloane球面编码表、正多面体几何

    found = false;
    points = [];
    minDist = 0;

    switch m
        case 2
            % 对径点，最小距离 = 2（直径）
            points = [0, 0, 1; 0, 0, -1];
            minDist = 2.0;
            found = true;
        case 3
            % 赤道等边三角形
            theta = (0:2)' * 2*pi/3;
            points = [cos(theta), sin(theta), zeros(3,1)];
            minDist = sqrt(3);  % ≈ 1.73205
            found = true;
        case 4
            % 正四面体
            points = [ 1,  1,  1;
                       1, -1, -1;
                      -1,  1, -1;
                      -1, -1,  1] / sqrt(3);
            minDist = sqrt(8/3);  % ≈ 1.63299
            found = true;
        case 6
            % 正八面体
            points = [ 1, 0, 0;
                      -1, 0, 0;
                       0, 1, 0;
                       0,-1, 0;
                       0, 0, 1;
                       0, 0,-1];
            minDist = sqrt(2);  % ≈ 1.41421
            found = true;
        case 12
            % 正二十面体
            phi = (1 + sqrt(5)) / 2;  % 黄金比例
            a = 1 / sqrt(1 + phi^2);
            b = phi * a;

            points = [
                 0,  a,  b;   0,  a, -b;   0, -a,  b;   0, -a, -b;
                 a,  b,  0;   a, -b,  0;  -a,  b,  0;  -a, -b,  0;
                 b,  0,  a;   b,  0, -a;  -b,  0,  a;  -b,  0, -a
            ];
            minDist = minPairwiseDist(points);
            found = true;

        otherwise
            % 未知精确解，将使用迭代优化
            found = false;
    end
end
