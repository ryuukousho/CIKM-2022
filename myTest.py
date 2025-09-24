

dec_inputs = [list() for i in range(3)]
print(dec_inputs)
b = [[0, 0], [0, 0], [0, 1], [0, 1]]
for i in b:
    if [0, 0] not in dec_inputs[0]:
        dec_inputs[0].append(i)
print(dec_inputs)