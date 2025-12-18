def auto_factorize_shape(size, num_cores):
    """
    Factorize 'size' into 'num_cores' factors such that their product is close to 'size' 
    (ideally equal, but we can't change the layer size arbitrarily so strictly speaking 
    we need exact factors if we don't use padding. 
    However, exact factorization into specific K factors is hard for primes.
    
    For a general robust solution in neural networks (Tensorization), 
    we usually pad the dimension to be factorizable.
    
    Here, for simplicity and to avoid changing the base layer, let's assume 
    we find the best factorization and if not perfect, we might need a workaround.
    But usually in papers like Tensor Ring Nets, they fix the hidden dims to be powers of 2 or specific products.
    
    Let's try a simple greedy approach: find largest factors.
    """
    
    # Simple recursive factorization
    factors = []
    
    def get_factors(n):
        f_list = []
        import math
        for i in range(2, int(math.sqrt(n)) + 1):
            if n % i == 0:
                f_list.append(i)
                if i*i != n:
                    f_list.append(n // i)
        f_list.sort()
        return f_list

    # Strategy: 
    # We need k factors.
    # We iteratively split the number.
    
    current_factors = [size]
    while len(current_factors) < num_cores:
        # Find the largest factor in current list
        largest_idx = -1
        largest_val = -1
        for i, val in enumerate(current_factors):
            if val > largest_val:
                largest_val = val
                largest_idx = i
                
        # Split it
        possible_factors = get_factors(largest_val)
        if not possible_factors:
            # Prime number, can't split further. 
            # We must set num_cores to be smaller or pad.
            # For now, let's just append 1s if we can't split
            current_factors.append(1) 
            continue
            
        # Pick a split that is closest to sqrt (balanced)
        best_split = possible_factors[0]
        import math
        min_diff = abs(best_split - math.sqrt(largest_val))
        
        for f in possible_factors:
            diff = abs(f - math.sqrt(largest_val))
            if diff < min_diff:
                min_diff = diff
                best_split = f
                
        factor1 = best_split
        factor2 = largest_val // best_split
        
        current_factors.pop(largest_idx)
        current_factors.append(factor1)
        current_factors.append(factor2)
        
    # Sort to be nice
    # current_factors.sort() 
    return current_factors

# Test
print(f"1024, 3 cores: {auto_factorize_shape(1024, 3)}") # Expect [8, 8, 16] or similar
print(f"768, 3 cores: {auto_factorize_shape(768, 3)}")
print(f"512, 4 cores: {auto_factorize_shape(512, 4)}")
