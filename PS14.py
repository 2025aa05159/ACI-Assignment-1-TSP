import os
import numpy as np

# Core Configuration Settings
GROUP_ID = "G030"
PROBLEM_ID = "PS14"  
INPUT_FILE = f"input{PROBLEM_ID}.txt"
OUTPUT_FILE = f"output{PROBLEM_ID}.txt"

class AntTour:
    """
    Tracks the sequence of cities visited by a single ant.
    Includes custom error handling for capacity limits.
    """
    def __init__(self, max_cities):
        self.max_cities = max_cities
        self.history = []

    def add_city(self, city):
        if len(self.history) >= self.max_cities:
            raise OverflowError("Tour capacity exceeded.")
        self.history.append(city)

    def pop_city(self):
        if not self.history:
            raise IndexError("Tour is already empty.")
        return self.history.pop()
    
    def get_sequence(self):
        return self.history

    def current_city(self):
        if not self.history:
            raise IndexError("No current city assigned.")
        return self.history[-1]

    def __len__(self):
        return len(self.history)


class AntColonyOptimization:
    """
    Solves the Traveling Salesperson Problem using the Ant Colony Metaheuristic.
    """
    def __init__(self, cost_matrix, num_ants, max_epochs, alpha, beta, rho):
        try:
            self.cost_matrix = np.array(cost_matrix, dtype=float)
            if self.cost_matrix.shape[0] != self.cost_matrix.shape[1]:
                raise ValueError("The distance matrix must be square.")
        except Exception as e:
            print(f"Initialization error: {e}")
            return

        self.num_ants = num_ants
        self.max_epochs = max_epochs
        self.alpha = alpha  # Pheromone importance weight
        self.beta = beta    # Distance heuristic importance weight
        self.rho = rho      # Evaporation rate
        self.num_cities = len(self.cost_matrix)
        
        # Initialize pheromones equally across all edges
        self.pheromones = np.ones((self.num_cities, self.num_cities)) / self.num_cities
        
        # Precompute visibility heuristics (1 / distance)
        self.heuristic = np.zeros_like(self.cost_matrix)
        with np.errstate(divide='ignore', invalid='ignore'):
            self.heuristic = np.where(self.cost_matrix > 0, 1.0 / self.cost_matrix, 0)

    def run(self):
        best_tour = None
        best_cost = float('inf')

        try:
            for epoch in range(self.max_epochs):
                tours = self._build_colony_tours()
                self._update_pheromones(tours)
                
                # Identify the optimal route in the current iteration
                for tour, cost in tours:
                    if cost < best_cost:
                        best_cost = cost
                        best_tour = tour
        except Exception as e:
            print(f"Execution failed: {e}")
            
        return best_tour, best_cost

    def _build_colony_tours(self):
        tours = []
        for ant in range(self.num_ants):
            tour = self._find_single_tour()
            if tour:
                cost = self._calculate_tour_cost(tour)
                tours.append((tour, cost))
        return tours

    def _find_single_tour(self):
        tracker = AntTour(self.num_cities)
        try:
            # Place the ant at a random starting city
            start_city = np.random.randint(self.num_cities)
            tracker.add_city(start_city)
            visited = {start_city}

            # Complete the graph traversal step-by-step
            while len(tracker) < self.num_cities:
                current = tracker.current_city()
                next_city = self._select_next_city(current, visited)
                tracker.add_city(next_city)
                visited.add(next_city)
                
            return tracker.get_sequence()
        except Exception:
            return None

    def _select_next_city(self, current, visited):
        probabilities = np.zeros(self.num_cities)
        for city in range(self.num_cities):
            if city not in visited:
                # Standard state-transition formula balancing pheromones and visibility
                pheromone_factor = self.pheromones[current][city] ** self.alpha
                heuristic_factor = self.heuristic[current][city] ** self.beta
                probabilities[city] = pheromone_factor * heuristic_factor
                
        total_prob = np.sum(probabilities)
        if total_prob == 0:
            # Fallback pathing selection rule for isolated nodes
            remaining = list(set(range(self.num_cities)) - visited)
            return np.random.choice(remaining)
            
        # Normalize probability weights
        probabilities = probabilities / total_prob
        return np.random.choice(range(self.num_cities), p=probabilities)

    def _calculate_tour_cost(self, tour):
        total_cost = 0
        try:
            for i in range(len(tour)):
                total_cost += self.cost_matrix[tour[i]][tour[(i + 1) % self.num_cities]]
            return total_cost
        except IndexError:
            return float('inf')

    def _update_pheromones(self, tours):
        # Evaporate current pheromone tracks
        self.pheromones *= (1 - self.rho)
        
        # Deposit new pheromones inversely proportional to path costs
        for tour, cost in tours:
            if cost > 0:
                deposit_amount = 1.0 / cost
                for i in range(len(tour)):
                    city_a = tour[i]
                    city_b = tour[(i + 1) % self.num_cities]
                    # Update undirected edges symmetrically
                    self.pheromones[city_a][city_b] += deposit_amount
                    self.pheromones[city_b][city_a] += deposit_amount


def read_input_file(file_path):
    """
    Parses structural distance matrix sets from a plain text layout.
    """
    matrices = []
    current_matrix = []
    
    try:
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                
                if not line:
                    if current_matrix:
                        matrices.append(current_matrix)
                        current_matrix = []
                    continue
                
                if any(w in line.lower() for w in ["case", "cities", "matrix", "dimension"]):
                    if current_matrix:
                        matrices.append(current_matrix)
                        current_matrix = []
                    continue
                
                try:
                    row = [float(val) for val in line.split()]
                    if len(row) <= 1:
                        if current_matrix:
                            matrices.append(current_matrix)
                            current_matrix = []
                        continue
                        
                    current_matrix.append(row)
                    if len(current_matrix) == len(row):
                        matrices.append(current_matrix)
                        current_matrix = []
                        
                except ValueError:
                    continue
                    
            if current_matrix:
                matrices.append(current_matrix)
                
        return [m for m in matrices if len(m) > 0 and len(m) == len(m[0])]
        
    except FileNotFoundError:
        print(f"Error: Missing initialization file path '{file_path}'")
        return []


# Main Execution Block
if __name__ == "__main__":
    if not os.path.exists(INPUT_FILE):
        print(f"Execution Error: Missing target file {INPUT_FILE}")
    else:
        matrices = read_input_file(INPUT_FILE)
        epochs = 100 
        output_buffer = []

        for idx, matrix in enumerate(matrices):
            n_cities = len(matrix)
            case_num = idx + 1
            output_buffer.append(f"Case {case_num}")

            best_tour = None
            best_cost = float('inf')

            # Scenario 1: Heuristic Visibility-Dominated Exploration (beta = 3.0)
            aco_1 = AntColonyOptimization(
                cost_matrix=matrix, num_ants=n_cities, max_epochs=epochs,
                alpha=1.0, beta=3.0, rho=0.5
            )
            tour_1, cost_1 = aco_1.run()
            if tour_1 and cost_1 < best_cost:
                best_cost = cost_1
                best_tour = tour_1

            # Scenario 2: Pheromone History-Dominated Exploitation (alpha = 2.0)
            aco_2 = AntColonyOptimization(
                cost_matrix=matrix, num_ants=n_cities, max_epochs=epochs,
                alpha=2.0, beta=1.0, rho=0.3
            )
            tour_2, cost_2 = aco_2.run()
            if tour_2 and cost_2 < best_cost:
                best_cost = cost_2
                best_tour = tour_2

            # Re-align tour path format to ensure it launches from vertex 0
            if best_tour:
                if 0 in best_tour:
                    offset = best_tour.index(0)
                    best_tour = best_tour[offset:] + best_tour[:offset]
                
                full_loop = best_tour + [best_tour[0]]
                output_buffer.append(f"Tour: {'->'.join(map(str, full_loop))}")
                output_buffer.append(f"Cost: {best_cost:.0f}")

        final_output = "\n".join(output_buffer)

        # UNCOMMENT FOR LOCAL TESTING 
        # print(final_output)

        # Secure file modification sequences
        if os.path.exists(OUTPUT_FILE):
            try:
                os.remove(OUTPUT_FILE)
            except Exception:
                pass

        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            f.write(final_output)
            f.flush()
            os.fsync(f.fileno())
        
        print(f"Compilation complete! Results logged into '{OUTPUT_FILE}' for group {GROUP_ID}.")
