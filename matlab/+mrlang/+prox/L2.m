classdef L2 < mrlang.prox.ProxOp
    %L2 L2-norm squared proximal operator (Tikhonov shrinkage).
    %   L2 computes the proximal operator for the weighted squared L2 norm:
    %
    %       prox_{alpha * lambda * ||.||_2^2}(x)
    %           = x / (1 + 2 * alpha * lambda)
    %
    %   Supports complex-valued and gpuArray inputs.
    %
    %   Example:
    %       prox = mrlang.prox.L2(0.01);
    %       z = prox.eval(1.0, x);

    properties (SetAccess = private)
        Lambda  % Regularization weight (positive scalar)
    end

    methods
        function obj = L2(lambda)
            %L2 Construct an L2 proximal operator.
            %   obj = L2() uses lambda = 1.0.
            %   obj = L2(lambda) uses the specified regularization weight.
            arguments
                lambda (1,1) double { mustBePositive } = 1.0
            end
            obj.Lambda = lambda;
        end

        function z = eval(obj, alpha, x)
            %EVAL Tikhonov shrinkage.
            %   z = eval(obj, alpha, x) computes x / (1 + 2*alpha*lambda).
            z = x ./ (1 + 2 * alpha * obj.Lambda);
        end
    end
end
