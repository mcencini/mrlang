classdef CG < mrlang.iter.Solver
    %CG Conjugate Gradient solver for normal equations.
    %   CG solves the normal equations A'*A*x = A'*y using the standard
    %   Conjugate Gradient method. This is equivalent to solving
    %   min ||A*x - y||_2^2 when A is a LinOp.
    %
    %   The solver uses A.normal(x) = A'*(A*x) for the matrix-vector
    %   product and A.adjoint(y) for the right-hand side.
    %
    %   Supports gpuArray data transparently.
    %
    %   Example:
    %       solver = mrlang.iter.CG(A, 'niter', 100, 'tol', 1e-8);
    %       x = solver.run(y);

    properties (SetAccess = private)
        A       % Linear operator (LinOp)
        Niter   % Maximum number of iterations
        Tol     % Convergence tolerance on relative residual
    end

    methods
        function obj = CG(A, options)
            %CG Construct a Conjugate Gradient solver.
            %   obj = CG(A) creates a CG solver for operator A.
            %   obj = CG(A, 'niter', n, 'tol', t) sets iteration limit and tolerance.
            arguments
                A       mrlang.linop.LinOp
                options.niter (1,1) { mustBePositive, mustBeInteger } = 50
                options.tol   (1,1) double { mustBePositive } = 1e-6
            end
            obj.A = A;
            obj.Niter = options.niter;
            obj.Tol = options.tol;
        end

        function x = run(obj, y, x0)
            %RUN Execute CG on the normal equations A'*A*x = A'*y.
            arguments
                obj
                y
                x0 = []
            end

            % Right-hand side: b = A' * y
            b = obj.A.adjoint(y);

            % Initialize
            if isempty(x0)
                x = zeros(size(b), 'like', b);
            else
                x = x0;
            end

            r = b - obj.A.normal(x);
            p = r;
            rs_old = sum(conj(r(:)) .* r(:));

            for k = 1:obj.Niter
                Ap = obj.A.normal(p);
                pAp = sum(conj(p(:)) .* Ap(:));
                alpha = rs_old / pAp;
                x = x + alpha * p;
                r = r - alpha * Ap;
                rs_new = sum(conj(r(:)) .* r(:));

                if sqrt(abs(rs_new)) < obj.Tol * sqrt(abs(sum(conj(b(:)) .* b(:))))
                    break;
                end

                p = r + (rs_new / rs_old) * p;
                rs_old = rs_new;
            end
        end
    end
end
