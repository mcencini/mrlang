classdef LSQR < mrlang.iter.Solver
    %LSQR LSQR solver for least-squares problems.
    %   LSQR solves min ||A*x - y||_2^2 (optionally with Tikhonov damping
    %   min ||A*x - y||_2^2 + damp^2 * ||x||_2^2) using the Golub-Kahan
    %   bidiagonalization procedure.
    %
    %   Based on Paige & Saunders (1982). Supports complex-valued and
    %   gpuArray data transparently.
    %
    %   Example:
    %       solver = mrlang.iter.LSQR(A, 'niter', 100, 'damp', 0.01);
    %       x = solver.run(y);

    properties (SetAccess = private)
        A       % Linear operator (LinOp)
        Niter   % Maximum number of iterations
        Tol     % Convergence tolerance
        Damp    % Tikhonov damping parameter
    end

    methods
        function obj = LSQR(A, options)
            %LSQR Construct an LSQR solver.
            %   obj = LSQR(A) creates an LSQR solver for operator A.
            %   obj = LSQR(A, 'niter', n, 'tol', t, 'damp', d) sets options.
            arguments
                A       mrlang.linop.LinOp
                options.niter (1,1) { mustBePositive, mustBeInteger } = 50
                options.tol   (1,1) double { mustBeNonnegative } = 1e-6
                options.damp  (1,1) double { mustBeNonnegative } = 0.0
            end
            obj.A = A;
            obj.Niter = options.niter;
            obj.Tol = options.tol;
            obj.Damp = options.damp;
        end

        function x = run(obj, y, x0)
            %RUN Execute LSQR via Golub-Kahan bidiagonalization.
            arguments
                obj
                y
                x0 = []
            end

            damp = obj.Damp;

            % Initialize bidiagonalization
            if ~isempty(x0)
                u = y - obj.A.forward(x0);
            else
                u = y;
            end
            beta = sqrt(sum(abs(u(:)).^2));
            u = u / beta;

            v = obj.A.adjoint(u);
            alpha = sqrt(sum(abs(v(:)).^2));
            v = v / alpha;

            w = v;
            if ~isempty(x0)
                x = x0;
            else
                x = zeros(size(v), 'like', v);
            end

            phibar = beta;
            rhobar = alpha;

            for k = 1:obj.Niter
                % Bidiagonalization step
                u = obj.A.forward(v) - alpha * u;
                beta = sqrt(sum(abs(u(:)).^2));
                u = u / beta;

                v = obj.A.adjoint(u) - beta * v;
                alpha = sqrt(sum(abs(v(:)).^2));
                v = v / alpha;

                % Handle damping
                rhobar1 = sqrt(rhobar^2 + damp^2);
                cs1 = rhobar / rhobar1;
                phibar = cs1 * phibar;
                rhobar = rhobar1;

                % Construct and apply rotation
                rho = sqrt(rhobar^2 + beta^2);
                cs = rhobar / rho;
                sn = beta / rho;
                theta = sn * alpha;
                rhobar = -cs * alpha;
                phi = cs * phibar;
                phibar = sn * phibar;

                % Update solution
                x = x + (phi / rho) * w;
                w = v - (theta / rho) * w;

                % Check convergence
                if abs(phibar) < obj.Tol
                    break;
                end
            end
        end
    end
end
