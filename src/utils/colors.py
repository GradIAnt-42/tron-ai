class Colors:
    """
    Class to handle RGB color display in the terminal.
    """

    @staticmethod
    def print_with_rgb(text, rgb_color, with_bolt=False, end='\n'):
        """
        Prints text with the specified RGB color in the terminal.
        
        Args:
            text (str): The text to display.
            rgb_color (tuple[int, int, int]): The RGB color as a tuple (red, green, blue).
            with_bolt (bool): If True, the text will be bold.
            end (str): The end character to use (default '\n').
        """
        
        r, g, b = rgb_color
        bold_code = "\033[1m" if with_bolt else ""
        reset_code = "\033[0m"
        print(f"{bold_code}\033[38;2;{r};{g};{b}m{text}{reset_code}", end=end)

    @staticmethod
    def mix_colors(palette):
        """
        Blends two RGB colors using a given ratio.
        
        Args:
            palette (list[tuple[int, int, int]]): A list containing RGB color tuples.
        
        Returns:
            tuple[int, int, int]: The resulting color after blending.
        """

        N = len(palette)
        r = int(sum(color[0] for color in palette) / N)
        g = int(sum(color[1] for color in palette) / N)
        b = int(sum(color[2] for color in palette) / N)
        return (r, g, b)
