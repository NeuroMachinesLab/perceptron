package ai.neuromachines.perceptron;

import lombok.experimental.UtilityClass;

@UtilityClass
public class Assert {

    public static void isTrue(boolean expression, String message) {
        if (!expression) {
            throw new IllegalArgumentException(message);
        }
    }

    public static <T> T isInstanceOf(Object obj, Class<? extends T> type) {
        if (type.isInstance(obj)) {
            return type.cast(obj);
        }
        String actual = (obj == null) ? "null" : obj.getClass().getSimpleName();
        throw new IllegalArgumentException(type.getSimpleName() + " is expected, got " + actual);
    }
}
