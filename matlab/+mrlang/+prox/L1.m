classdef L1 < mrlang.prox.ProxOp
    %L1 L1-norm proximal operator (soft thresholding).
    %   L1 computes the proximal operator for the weighted L1 norm:
    %
    %       prox_{alpha * lambda * ||.||_1}(x)
    %           = sign(x) .* max(|x| - alpha * lambda, 0)
    %
    %   This is equivalent to soft thresholding with threshold alpha*lambda.
    %   Supports complex-valued and gpuArray inputs.
    %
    %   Example:
    %       prox = mrlang.prox.L1(0.1);
    %       z = prox.eval(1.0, x);

    properties (SetAccess = private)
        Lambda  % Regularization weight (positive scalar)
    end

    methods
        function obj = L1(lambda)
            %L1 Construct an L1 proximal operator.
            %   obj = L1() uses lambda = 1.0.
            %   obj = L1(lambda) uses the specified regularization weight.
            arguments
                lambda (1,1) double { mustBePositive } = 1.0
            end
            obj.Lambda = lambda;
        end

        function z = eval(obj, alpha, x)
            %EVAL Soft thresholding.
            %   z = eval(obj, alpha, x) computes sign(x).*max(|x|-alpha*lambda, 0).
            thresh = alpha * obj.Lambda;
            z = sign(x) .* max(abs(x) - thresh, 0);
        end
    end
end
