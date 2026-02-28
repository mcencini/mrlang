classdef LSMR < mrlang.iter.Solver
    %LSMR LSMR solver for least-squares problems.
    %   LSMR solves min ||A*x - y||_2^2 (optionally with Tikhonov damping
    %   min ||A*x - y||_2^2 + damp^2 * ||x||_2^2) using the Golub-Kahan
    %   bidiagonalization with MINRES-like acceleration.
    %
    %   Based on Fong & Saunders (2011). Generally converges faster than
    %   LSQR. Supports complex-valued and gpuArray data transparently.
    %
    %   Example:
    %       solver = mrlang.iter.LSMR(A, 'niter', 100, 'damp', 0.01);
    %       x = solver.run(y);

    properties (SetAccess = private)
        A       % Linear operator (LinOp)
        Niter   % Maximum number of iterations
        Tol     % Convergence tolerance
        Damp    % Tikhonov damping parameter
    end

    methods
        function obj = LSMR(A, options)
            %LSMR Construct an LSMR solver.
            %   obj = LSMR(A) creates an LSMR solver for operator A.
            %   obj = LSMR(A, 'niter', n, 'tol', t, 'damp', d) sets options.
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
            %RUN Execute LSMR via Golub-Kahan bidiagonalization with MINRES.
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

            if ~isempty(x0)
                x = x0;
            else
                x = zeros(size(v), 'like', v);
            end

            % Initialize LSMR variables
            alphabar = alpha;
            zetabar = alpha * beta;
            rho = 1;
            rhobar = 1;
            cbar = 1;
            sbar = 0;
            h = v;
            hbar = zeros(size(v), 'like', v);

            for k = 1:obj.Niter
                % Bidiagonalization step
                u = obj.A.forward(v) - alpha * u;
                beta = sqrt(sum(abs(u(:)).^2));
                u = u / beta;

                v = obj.A.adjoint(u) - beta * v;
                alpha = sqrt(sum(abs(v(:)).^2));
                v = v / alpha;

                % Handle damping
                chat = alphabar / sqrt(alphabar^2 + damp^2);
                shat = damp / sqrt(alphabar^2 + damp^2);
                alphahat = sqrt(alphabar^2 + damp^2);
                rhoold = rho;

                % Construct rotation
                rho = sqrt(alphahat^2 + beta^2);
                cs = alphahat / rho;
                sn = beta / rho;
                thetanew = sn * alpha;
                alphabar = cs * alpha;

                % LSMR-specific update
                thetabar = sbar * rho;
                rhotemp = cbar * rho;
                rhobar_new = sqrt(rhotemp^2 + thetanew^2);
                cbar = rhotemp / rhobar_new;
                sbar = thetanew / rhobar_new;
                zeta = cbar * zetabar;
                zetabar = -sbar * zetabar;

                % Update solution
                hbar = h - (thetabar * rho / (rhoold * rhobar)) * hbar;
                x = x + (zeta / (rho * rhobar_new)) * hbar;
                h = v - (thetanew / rho) * h;
                rhobar = rhobar_new;

                % Check convergence
                if abs(zetabar) < obj.Tol
                    break;
                end
            end
        end
    end
end
