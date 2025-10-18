import random

rectangle = ((0,1),(0,1))

def generate_data(rect,n):
    def in_rect(x):
        return rect[0][0] <= x[0] and rect[0][1] >= x[0] and rect[1][0] <= x[1] and rect[1][1] >= x[1]

    data = []
    for _ in range(n):
        x = (random.uniform(-10,10),(random.uniform(-10,10)))
        y = in_rect(x)

        data.append((x,y))

    return data


bayes_estimater = lambda x: rectangle[0][0] <= x[0] and rectangle[0][1] >= x[0] and rectangle[1][0] <= x[1] and rectangle[1][1] >= x[1]

def find_rectangle(data):
    inside = [x[0] for x in list(filter(lambda x: x[1], data))]
    if len(inside) == 0:
        guess_rectangle = ((0,0),(0,0))
    else:
        top_elem = max([x[1] for x in inside])
        bottom_elem = min([x[1] for x in inside])
        right_elem = max([x[0] for x in inside])
        left_elem = min([x[0] for x in inside])

        guess_rectangle = ((left_elem, right_elem), (bottom_elem, top_elem))
    return guess_rectangle



def risk(r):
    area = ((rectangle[1][1]-rectangle[1][0])*(rectangle[0][1]-rectangle[0][0])) - ((r[1][1]-r[1][0])*(r[0][1]-r[0][0]))
    return area/400

def empirical_risk(r,n):
    h = lambda x: r[0][0] <= x[0] and r[0][1] >= x[0] and r[1][0] <= x[1] and r[1][1] >= x[1]

    data = generate_data(rectangle,n)

    total_loss = 0
    for x in data:
        if h(x[0]) != x[1]:
            total_loss += 1

    return total_loss/n

def chance_of_low_risk(data_points, training_number, epsilon):
    risks = []
    for _ in range(training_number):
        data = generate_data(rectangle, data_points)
        r = find_rectangle(data)

        risks.append(risk(r))

    return (len(list(filter(lambda x: x<epsilon, risks)))/training_number)
