classdef (Abstract) ProxOp
    %PROXOP Abstract base class for proximal operators.
    %   ProxOp defines the interface for proximal operators used in
    %   iterative optimization algorithms. A proximal operator computes:
    %
    %       prox_{alpha * g}(x) = argmin_z [ 0.5 * ||z - x||^2 + alpha * g(z) ]
    %
    %   Subclasses must implement the eval() method.
    %
    %   Example:
    %       prox = mrlang.prox.L1(0.1);
    %       z = prox.eval(alpha, x);

    methods (Abstract)
        z = eval(obj, alpha, x)
        %EVAL Evaluate the proximal operator.
        %   z = eval(obj, alpha, x) computes prox_{alpha * g}(x).
        %
        %   Parameters:
        %       alpha - Step size (positive scalar)
        %       x     - Input array (supports gpuArray)
        %
        %   Returns:
        %       z     - Proximal point
    end
end
