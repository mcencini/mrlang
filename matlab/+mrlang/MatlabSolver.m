classdef MatlabSolver < mrlang.iter.Solver
    %MATLABSOLVER Wrap a MATLAB function handle as a Solver.
    %   MatlabSolver wraps a user-provided function handle into a Solver,
    %   enabling use within the mrlang iterative framework.
    %
    %   This is the low-performance wrapper for custom MATLAB solvers.
    %   The function handle should accept (y) or (y, x0) and return the
    %   solution estimate x.
    %
    %   Supports gpuArray data if the provided function handle does.
    %
    %   Example:
    %       solve_fcn = @(y, x0) my_custom_solver(A, y, x0);
    %       solver = mrlang.MatlabSolver(solve_fcn);
    %       x = solver.run(y);
    %       x = solver.run(y, x0);

    properties (SetAccess = private)
        SolveFcn    % Function handle: (y, x0) -> x
    end

    methods
        function obj = MatlabSolver(solve_fcn)
            %MATLABSOLVER Construct a Solver from a function handle.
            %   obj = MatlabSolver(fcn) wraps fcn as a Solver.
            %   fcn must accept (y, x0) and return x.
            arguments
                solve_fcn function_handle
            end
            obj.SolveFcn = solve_fcn;
        end

        function x = run(obj, y, x0)
            %RUN Execute the wrapped solver function.
            arguments
                obj
                y
                x0 = []
            end
            if isempty(x0)
                x = obj.SolveFcn(y);
            else
                x = obj.SolveFcn(y, x0);
            end
        end
    end
end
