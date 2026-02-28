classdef (Abstract) Solver
    %SOLVER Abstract base class for iterative solvers.
    %   Solver defines the interface for iterative algorithms that solve
    %   linear or regularized inverse problems. All solvers operate on
    %   LinOp instances and support gpuArray data.
    %
    %   Subclasses must implement the run() method.
    %
    %   Example:
    %       solver = mrlang.iter.CG(A);
    %       x = solver.run(y);

    methods (Abstract)
        x = run(obj, y, x0)
        %RUN Execute the iterative solver.
        %   x = run(obj, y) solves the inverse problem for data y.
        %   x = run(obj, y, x0) uses x0 as the initial estimate.
        %
        %   Parameters:
        %       y  - Observed data array
        %       x0 - Initial estimate (optional)
        %
        %   Returns:
        %       x  - Solution estimate
    end
end
