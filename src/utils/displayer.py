def time_display(time, width, precision):
    """
    Format a time value into a string with specified width and precision.

    Args:
        time (float): The time value to format.
        width (int): The number of digits before the decimal point.
        precision (int): The number of digits after the decimal point.
    
    Returns:
        str: The formatted time string.
    """

    rounded_time = round(float(time), precision)
    splited_time = str(rounded_time).split('.')
    integer_part, decimal_part = splited_time if len(splited_time) == 2 else (splited_time[0], '')
    printable_time = '0'*(width - len(integer_part)) + str(rounded_time) + '0'*(precision - len(decimal_part))
    
    return printable_time
